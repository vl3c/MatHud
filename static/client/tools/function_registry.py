"""
MatHud Function Registry System

Central registry for mapping AI function names to their implementations.
Manages available functions and defines which operations support undo/redo functionality.

Function Categories:
    - Canvas operations: reset, clear, undo, redo
    - Geometric shapes: points, segments, vectors, triangles, rectangles, circles, ellipses
    - Mathematical functions: plotting, evaluation, symbolic computation
    - Object transformations: translate, rotate
    - Workspace management: save, load, list, delete
    - Special features: colored areas, angle measurement, testing

Dependencies:
    - utils: The math behind the calculation tools
    - process_function_calls: Expression evaluation facade
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, cast

from chat.prompt_canvas_state import with_dataset_summaries
from tools import canvas_name_tools
from tools import dataset_tools
from tools import delete_tool
from tools import flat_shapes
from tools import no_op_tools
from tools import parameter_tools
from tools import relation_tools
from tools.creation_report import CreationReport
from tools.no_change_result import NoChangeResult
from utils.geometry.points import polar_to_rectangular, rectangular_to_polar
from expressions.unit_conversion import convert
from utils.calculus.derivatives import derivative
from utils.calculus.integrals import integral, numeric_integrate
from utils.calculus.limits import limit
from utils.cas.equation_systems import solve_numeric, solve_system_of_equations
from utils.cas.equations import solve
from utils.cas.rewrites import expand, factor, simplify
from utils.statistics.distribution_tool import compute_distribution_tool
from utils.statistics.inference_tool import chi_squared_test_tool, confidence_interval_tool, hypothesis_test_tool
from utils.statistics.tool import compute_descriptive_statistics_tool
from utils.style_utils import StyleUtils
from utils.cas.step_checker import StepChecker
from utils.cas.taylor import Taylor
from tools.process_function_calls import ProcessFunctionCalls
from tools.tool_kinds import UNDOABLE_TOOLS

# x or a bracket raised to a fraction with an odd denominator, as x^(1/3), (x-1)**(2/5) or x^(-1/3)
_ODD_ROOT_POWER = re.compile(r"[x)]\s*(?:\^|\*\*)\s*\(\s*(-?\d+)\s*/\s*(\d*[13579])\s*\)")

if TYPE_CHECKING:
    from chat.ai_interface import AIInterface
    from view.canvas import Canvas
    from workspace.workspace_manager import WorkspaceManager


class FunctionRegistry:
    """Static registry mapping function names to implementations and undo capabilities.

    Maintains the central mapping between AI function names and their Python implementations,
    and defines which functions support undo/redo operations for state management.
    """

    @staticmethod
    def _convert_coordinates(coord1: float, coord2: float, from_system: str, to_system: str) -> Dict[str, Any]:
        """Convert coordinates between rectangular/cartesian and polar systems.

        Args:
            coord1: First coordinate (x for rect-to-polar, r for polar-to-rect)
            coord2: Second coordinate (y for rect-to-polar, theta for polar-to-rect)
            from_system: Source system ("rectangular", "cartesian", or "polar")
            to_system: Target system ("rectangular", "cartesian", or "polar")

        Returns:
            Dict with converted coordinates
        """
        # Normalize "cartesian" to "rectangular" for consistency
        if from_system == "cartesian":
            from_system = "rectangular"
        if to_system == "cartesian":
            to_system = "rectangular"

        if from_system == to_system:
            return {"coord1": coord1, "coord2": coord2, "system": to_system}

        if from_system == "rectangular" and to_system == "polar":
            r, theta = rectangular_to_polar(coord1, coord2)
            return {"r": r, "theta": theta, "theta_degrees": theta * 180 / 3.141592653589793}
        elif from_system == "polar" and to_system == "rectangular":
            x, y = polar_to_rectangular(coord1, coord2)
            return {"x": x, "y": y}
        else:
            return {"error": f"Invalid conversion: {from_system} to {to_system}"}

    @staticmethod
    def _create_point_tool(canvas: "Canvas") -> Callable[..., Any]:
        """Build the create_point tool: PointManager.create_point, but an occupied spot is reported, not hidden.

        When a point already exists at (x, y) nothing is created, so the tool returns a
        NoChangeResult naming the existing point instead of reporting a new one.
        """

        def create_point(
            x: float, y: float, name: str = "", color: Optional[str] = None, extra_graphics: bool = True
        ) -> Any:
            existing = canvas.drawable_manager.point_manager.get_point(x, y)
            if existing is not None:
                return NoChangeResult(FunctionRegistry._existing_point_message(existing, name, color))
            return canvas.drawable_manager.point_manager.create_point(
                x, y, name, color=color, extra_graphics=extra_graphics
            )

        return create_point

    @staticmethod
    def _existing_point_message(point: Any, requested_name: Optional[str], requested_color: Optional[str]) -> str:
        """Say that a point already occupies the spot, and which requested properties were not applied."""
        message = (
            f"Point '{point.name}' already exists at ({FunctionRegistry._format_coordinate(point.x)}, "
            f"{FunctionRegistry._format_coordinate(point.y)}); no new point was created."
        )
        if requested_name and requested_name != point.name:
            message += f" The requested name '{requested_name}' was not applied."
        if requested_color:
            message += " The requested color was not applied."
        return message

    @staticmethod
    def _create_with_notes(
        canvas: "Canvas",
        tool_name: str,
        arguments: Dict[str, Any],
        create: Callable[..., Any],
        manager_name: str,
        notes_name: str,
    ) -> Any:
        """Run a create tool; when its manager left notes, return the creation report followed by them.

        Without notes the drawable is returned and ResultProcessor reports it as usual.
        """
        snapshot = CreationReport.take_snapshot(canvas, tool_name, arguments)
        created = create(**arguments)
        manager = getattr(canvas.drawable_manager, manager_name, None)
        notes = list(getattr(manager, notes_name, None) or [])
        if created is None or not notes:
            return created
        outcome = CreationReport.describe(tool_name, arguments, created, snapshot)
        lead = outcome.message if outcome is not None else f"Created '{getattr(created, 'name', '')}'."
        return lead + " " + " ".join(notes)

    @staticmethod
    def _create_polygon_tool(canvas: "Canvas") -> Callable[..., Any]:
        """Build the create_polygon tool: PolygonManager.create_polygon, but vertices moved to fit a subtype are
        reported, and vertices on one line refused."""
        polygon_manager = canvas.drawable_manager.polygon_manager

        def create_polygon(**arguments: Any) -> Any:
            flat_shapes.refuse_flat_polygon(polygon_manager.vertex_coordinates(arguments.get("vertices")))
            return FunctionRegistry._create_with_notes(
                canvas,
                "create_polygon",
                arguments,
                polygon_manager.create_polygon,
                "polygon_manager",
                "last_adjustment_notes",
            )

        return create_polygon

    @staticmethod
    def _create_circle_arc_tool(canvas: "Canvas") -> Callable[..., Any]:
        """Build the create_circle_arc tool: ArcManager.create_circle_arc, but a replaced endpoint is reported.

        An existing point off the circle is never moved; the arc gets a point at its
        projection instead, and the tool result says which point it used.
        """

        def create_circle_arc(**arguments: Any) -> Any:
            return FunctionRegistry._create_with_notes(
                canvas,
                "create_circle_arc",
                arguments,
                canvas.drawable_manager.arc_manager.create_circle_arc,
                "arc_manager",
                "last_endpoint_notes",
            )

        return create_circle_arc

    @staticmethod
    def _draw_function_tool(canvas: "Canvas") -> Callable[..., Any]:
        """Build the draw_function tool: FunctionManager.draw_function, but swapped bounds are reported
        and an unknown color is refused.

        Reversed bounds are swapped by the function manager; the tool then returns a message
        saying so instead of the generic success message.
        """

        def draw_function(
            function_string: str,
            name: str,
            left_bound: Optional[float] = None,
            right_bound: Optional[float] = None,
            color: Optional[str] = None,
            undefined_at: Optional[List[float]] = None,
        ) -> Any:
            StyleUtils.refuse_unknown_color(color)
            function = canvas.drawable_manager.function_manager.draw_function(
                function_string, name, left_bound, right_bound, color=color, undefined_at=undefined_at
            )
            swapped = left_bound is not None and right_bound is not None and left_bound > right_bound
            low = right_bound if swapped else left_bound
            power_note = FunctionRegistry._odd_root_power_note(function_string, low)
            if not swapped and not power_note:
                return function
            drawn_name = getattr(function, "name", name)
            if swapped:
                message = (
                    f"Function '{drawn_name}' was drawn with its bounds swapped to "
                    f"[{FunctionRegistry._format_coordinate(right_bound)}, "
                    f"{FunctionRegistry._format_coordinate(left_bound)}]: left_bound {left_bound} was greater "
                    f"than right_bound {right_bound}."
                )
            else:
                message = f"Function '{drawn_name}' was drawn."
            return f"{message} {power_note}" if power_note else message

        return draw_function

    @staticmethod
    def _odd_root_power_note(function_string: str, left_bound: Optional[float]) -> str:
        """A note when the expression raises to a fraction with an odd denominator, as x^(1/3) or
        x^(2/5), and the drawn range reaches x < 0: such a power is not real for a negative base,
        so that part is not drawn, though the model may expect the real root."""
        if left_bound is not None and left_bound >= 0:
            return ""
        powers = [(int(m.group(1)), int(m.group(2))) for m in _ODD_ROOT_POWER.finditer(function_string)]
        fractional = [(n, d) for n, d in powers if n % d != 0]
        if not fractional:
            return ""
        numerator, denominator = fractional[0]
        power = f"{numerator}/{denominator}"
        exponent = "" if numerator == 1 else f"^({numerator})" if numerator < 0 else f"^{numerator}"
        return (
            f"Note: a power of ({power}) is not real for a negative base, so the curve is not drawn "
            f"where that base is below 0. For the real root of a negative base u write "
            f"nthroot(u, {denominator}){exponent} instead of u^({power}), keeping the base as it is "
            f"(nthroot(x - 1, {denominator}){exponent} for (x - 1)^({power}))"
            + ("; cbrt(u) is nthroot(u, 3)." if denominator == 3 and numerator == 1 else ".")
        )

    @staticmethod
    def _format_coordinate(value: Any) -> str:
        """``1.0 -> '1'``, ``2.5 -> '2.5'``."""
        text = repr(float(value))
        return text[:-2] if text.endswith(".0") else text

    @staticmethod
    def get_available_functions(
        canvas: "Canvas", workspace_manager: "WorkspaceManager", ai_interface: Optional["AIInterface"] = None
    ) -> Dict[str, Any]:
        """Get the complete dictionary of all available functions with their implementations.

        Creates the mapping between AI function names and their bound Python methods,
        organizing functions by category for easier maintenance.

        Args:
            canvas (Canvas): Canvas instance for geometric and mathematical operations
            workspace_manager (WorkspaceManager): Manager for workspace persistence operations
            ai_interface (AIInterface, optional): Interface for testing functions

        Returns:
            dict: Complete mapping of function names to their bound implementations
        """

        def reads_names(tool_name: str, tool: Callable[..., Any]) -> Callable[..., Any]:
            return cast(Callable[..., Any], canvas_name_tools.reading_canvas_names(canvas, tool_name, tool))

        def reads_columns(tool_name: str, tool: Callable[..., Any]) -> Callable[..., Any]:
            return cast(Callable[..., Any], dataset_tools.reading_datasets(canvas, tool_name, tool))

        managers = canvas.drawable_manager
        functions: Dict[str, Any] = {
            # ===== CANVAS OPERATIONS =====
            "reset_canvas": canvas.reset,
            "clear_canvas": canvas.clear_drawing,
            "zoom": no_op_tools.zoom_tool(canvas),
            "get_current_canvas_state": lambda drawable_types=None, object_names=None, include_computations=True: {
                "type": "canvas_state",
                "value": with_dataset_summaries(
                    canvas.get_canvas_state_filtered(
                        drawable_types=drawable_types,
                        object_names=object_names,
                        include_computations=include_computations,
                    ),
                    managers.dataset_manager.datasets,
                ),
            },
            "delete_object": delete_tool.delete_object_tool(canvas),
            # ===== POINT OPERATIONS =====
            "create_point": parameter_tools.create_point_tool(canvas, FunctionRegistry._create_point_tool(canvas)),
            "update_point": parameter_tools.update_point_tool(
                canvas, no_op_tools.update_tool(canvas, "update_point", managers.point_manager.update_point)
            ),
            # ===== SEGMENT OPERATIONS =====
            "create_segment": managers.segment_manager.create_segment,
            "update_segment": no_op_tools.update_tool(
                canvas, "update_segment", managers.segment_manager.update_segment
            ),
            # ===== VECTOR OPERATIONS =====
            "create_vector": flat_shapes.create_vector_tool(managers.vector_manager.create_vector),
            "update_vector": no_op_tools.update_tool(canvas, "update_vector", managers.vector_manager.update_vector),
            # ===== POLYGON OPERATIONS =====
            "create_polygon": FunctionRegistry._create_polygon_tool(canvas),
            "update_polygon": no_op_tools.update_tool(
                canvas, "update_polygon", managers.polygon_manager.update_polygon
            ),
            # ===== CIRCLE OPERATIONS =====
            "create_circle": parameter_tools.create_circle_tool(canvas, managers.circle_manager.create_circle),
            "update_circle": no_op_tools.update_tool(canvas, "update_circle", managers.circle_manager.update_circle),
            # ===== CIRCLE ARC OPERATIONS =====
            "create_circle_arc": FunctionRegistry._create_circle_arc_tool(canvas),
            "update_circle_arc": no_op_tools.update_tool(
                canvas, "update_circle_arc", managers.arc_manager.update_circle_arc
            ),
            # ===== ELLIPSE OPERATIONS =====
            "create_ellipse": managers.ellipse_manager.create_ellipse,
            "update_ellipse": no_op_tools.update_tool(
                canvas, "update_ellipse", managers.ellipse_manager.update_ellipse
            ),
            # ===== LABEL OPERATIONS =====
            "create_label": managers.label_manager.create_label,
            "update_label": no_op_tools.update_tool(canvas, "update_label", managers.label_manager.update_label),
            # ===== FUNCTION PLOTTING =====
            "draw_function": parameter_tools.checked_plot_tool(
                "draw_function", FunctionRegistry._draw_function_tool(canvas)
            ),
            "update_function": no_op_tools.update_tool(
                canvas, "update_function", managers.function_manager.update_function
            ),
            "find_function_features": managers.function_manager.find_function_features,
            # ===== PIECEWISE FUNCTION PLOTTING =====
            "draw_piecewise_function": parameter_tools.checked_plot_tool(
                "draw_piecewise_function", managers.piecewise_function_manager.draw_piecewise_function
            ),
            "update_piecewise_function": no_op_tools.update_tool(
                canvas, "update_piecewise_function", managers.piecewise_function_manager.update_piecewise_function
            ),
            # ===== PARAMETRIC FUNCTION PLOTTING =====
            "draw_parametric_function": parameter_tools.checked_plot_tool(
                "draw_parametric_function", managers.parametric_function_manager.draw_parametric_function
            ),
            "update_parametric_function": no_op_tools.update_tool(
                canvas, "update_parametric_function", managers.parametric_function_manager.update_parametric_function
            ),
            # ===== POLAR FUNCTION PLOTTING =====
            "draw_polar_function": managers.polar_function_manager.draw_polar_function,
            "update_polar_function": no_op_tools.update_tool(
                canvas,
                "update_polar_function",
                managers.polar_function_manager.update_polar_function,
            ),
            # ===== IMPLICIT CURVES AND INEQUALITY REGIONS =====
            "draw_implicit_curve": managers.implicit_curve_manager.draw_implicit_curve,
            "update_implicit_curve": no_op_tools.update_tool(
                canvas,
                "update_implicit_curve",
                managers.implicit_curve_manager.update_implicit_curve,
            ),
            "shade_inequality": managers.implicit_curve_manager.shade_inequality,
            # ===== PARAMETERS (SLIDERS) =====
            "set_parameter": managers.parameter_manager.set_parameter,
            "animate_parameter": managers.parameter_manager.animate_parameter,
            # ===== DATASETS =====
            "create_dataset": managers.dataset_manager.create_dataset,
            "read_dataset": managers.dataset_manager.read_dataset,
            "update_dataset": managers.dataset_manager.update_dataset,
            "compute_column": managers.dataset_manager.compute_column,
            # ===== POINTS ON CURVES =====
            "create_point_on_curve": managers.curve_point_manager.create_point_on_curve,
            "trace_locus": managers.locus_manager.trace_locus,
            # ===== TANGENT AND NORMAL LINES =====
            "draw_tangent_line": managers.tangent_manager.create_tangent_line,
            "draw_normal_line": managers.tangent_manager.create_normal_line,
            # ===== GEOMETRIC CONSTRUCTIONS =====
            "construct_midpoint": managers.construction_manager.create_midpoint,
            "construct_perpendicular_bisector": managers.construction_manager.create_perpendicular_bisector,
            "construct_perpendicular_from_point": managers.construction_manager.create_perpendicular_from_point,
            "construct_angle_bisector": managers.construction_manager.create_angle_bisector,
            "construct_parallel_line": managers.construction_manager.create_parallel_line,
            "construct_circumcircle": managers.construction_manager.create_circumcircle,
            "construct_incircle": managers.construction_manager.create_incircle,
            # ===== OBJECT TRANSFORMATIONS =====
            "translate_object": no_op_tools.translate_tool(canvas),
            "rotate_object": canvas.transformations_manager.rotate_object,
            "reflect_object": canvas.transformations_manager.reflect_object,
            "scale_object": canvas.transformations_manager.scale_object,
            "shear_object": canvas.transformations_manager.shear_object,
            # ===== MATHEMATICAL OPERATIONS =====
            "evaluate_expression": canvas_name_tools.evaluate_with_canvas_names(
                canvas, parameter_tools.evaluate_expression_tool(ProcessFunctionCalls.evaluate_expression)
            ),
            "evaluate_linear_algebra_expression": ProcessFunctionCalls.evaluate_linear_algebra_expression,
            "convert": convert,
            "limit": reads_names("limit", limit),
            "derive": reads_names("derive", derivative),
            "integrate": reads_names("integrate", integral),
            "numeric_integrate": reads_names("numeric_integrate", numeric_integrate),
            "arc_length": managers.function_manager.arc_length,
            "simplify": reads_names("simplify", simplify),
            "expand": reads_names("expand", expand),
            "factor": reads_names("factor", factor),
            "solve": reads_names("solve", solve),
            "solve_system_of_equations": reads_names("solve_system_of_equations", solve_system_of_equations),
            "solve_numeric": reads_names("solve_numeric", solve_numeric),
            "check_steps": reads_names("check_steps", StepChecker.check_steps),
            "taylor_polynomial": reads_names("taylor_polynomial", Taylor.taylor_polynomial),
            # ===== CANVAS HISTORY =====
            "undo": canvas.undo,
            "redo": canvas.redo,
            # ===== WORKSPACE OPERATIONS =====
            "save_workspace": workspace_manager.save_workspace,
            "load_workspace": workspace_manager.load_workspace,
            "list_workspaces": workspace_manager.list_workspaces,
            "delete_workspace": workspace_manager.delete_workspace,
            # ===== COLORED AREA OPERATIONS =====
            "create_colored_area": managers.colored_area_manager.create_colored_area,
            "create_region_colored_area": managers.colored_area_manager.create_region_colored_area,
            "update_colored_area": managers.colored_area_manager.update_colored_area,
            # ===== GRAPH OPERATIONS =====
            "generate_graph": managers.graph_manager.generate_graph,
            "analyze_graph": managers.graph_manager.analyze_graph,
            # ===== RELATION INSPECTION =====
            "inspect_relation": relation_tools.inspect_relation_tool(canvas),
            "find_intersections": managers.intersection_manager.find_intersections,
            # ===== PLOT OPERATIONS =====
            "plot_distribution": managers.statistics_manager.plot_distribution,
            "plot_bars": reads_columns("plot_bars", managers.statistics_manager.plot_bars),
            "plot_histogram": reads_columns("plot_histogram", managers.data_plot_manager.plot_histogram),
            "plot_box": reads_columns("plot_box", managers.data_plot_manager.plot_box),
            "plot_scatter": reads_columns("plot_scatter", managers.data_plot_manager.plot_scatter),
            "plot_sequence": managers.sequence_plot_manager.plot_sequence,
            "plot_cobweb": managers.sequence_plot_manager.plot_cobweb,
            "fit_regression": reads_columns("fit_regression", managers.statistics_manager.fit_regression),
            "compute_descriptive_statistics": reads_columns(
                "compute_descriptive_statistics", compute_descriptive_statistics_tool
            ),
            "compute_distribution": compute_distribution_tool,
            "hypothesis_test": reads_columns("hypothesis_test", hypothesis_test_tool),
            "confidence_interval": reads_columns("confidence_interval", confidence_interval_tool),
            "chi_squared_test": reads_columns("chi_squared_test", chi_squared_test_tool),
            # ===== ANGLE OPERATIONS =====
            "create_angle": managers.angle_manager.create_angle,
            "update_angle": no_op_tools.update_tool(canvas, "update_angle", managers.angle_manager.update_angle),
            # ===== AREA CALCULATION =====
            "calculate_area": lambda expression: ProcessFunctionCalls.calculate_area(expression, canvas),
            # ===== COORDINATE SYSTEM OPERATIONS =====
            "set_coordinate_system": no_op_tools.set_coordinate_system_tool(canvas),
            "convert_coordinates": FunctionRegistry._convert_coordinates,
            "set_grid_visible": no_op_tools.set_grid_visible_tool(canvas),
        }

        # Add testing functions if ai_interface is provided
        if ai_interface is not None:
            functions["run_tests"] = ai_interface.run_tests
            functions["show_explanation"] = ai_interface.explanation_tool.show_explanation

        # Add tool search function (makes request to backend)
        get_model_id = ai_interface.turn_model_id if ai_interface is not None else None
        functions["search_tools"] = FunctionRegistry._create_search_tools_handler(get_model_id)

        return functions

    @staticmethod
    def _search_model_id(get_model_id: Optional[Callable[[], str]]) -> Optional[str]:
        """The model whose provider runs a tool search: the turn's, else the selected one."""
        try:
            if get_model_id is not None:
                return get_model_id() or None
            from browser import document

            return str(document["ai-model-selector"].value) or None
        except Exception:
            return None  # Model selector not available

    @staticmethod
    def _create_search_tools_handler(
        get_model_id: Optional[Callable[[], str]] = None,
    ) -> Callable[..., Dict[str, Any]]:
        """Create a handler for the search_tools function.

        Returns a function that makes a request to the backend /search_tools endpoint.
        ``get_model_id`` gives the running turn's model, so the search uses the provider
        that serves the turn even if another model was picked mid-turn.
        """

        def search_tools(query: str, max_results: int | None = None) -> dict:
            """Search for tools matching a query description.

            Args:
                query: Description of what the user wants to accomplish.
                max_results: Maximum number of tools to return (default: 5, max: 6).

            Returns:
                Dict with the names of the matching tools, which the server loads.
            """
            # Handle None or invalid max_results
            if max_results is None or not isinstance(max_results, int):
                max_results = 5

            # Default result structure
            default_result: dict = {"tools": [], "count": 0, "query": query, "error": None}

            # In Brython environment, use browser.ajax
            try:
                from browser import ajax
                import json as json_module

                ai_model = FunctionRegistry._search_model_id(get_model_id)

                # Use XMLHttpRequest directly for synchronous request (more reliable)
                req = ajax.Ajax()
                req.open("POST", "/search_tools", False)  # Synchronous
                req.set_header("Content-Type", "application/json")

                payload = {"query": query, "max_results": max_results}
                if ai_model:
                    payload["ai_model"] = ai_model

                try:
                    req.send(json_module.dumps(payload))
                except Exception as e:
                    default_result["error"] = f"Request send failed: {e}"
                    return default_result

                # After synchronous send(), we can directly access status and text
                if req.status == 200:
                    try:
                        response = json_module.loads(req.text)
                        if response.get("status") == "success" and response.get("data"):
                            return cast(Dict[str, Any], response["data"])
                        else:
                            default_result["error"] = response.get("message", "Unknown error")
                    except Exception as e:
                        default_result["error"] = f"Response parse error: {e}"
                else:
                    default_result["error"] = f"Request failed with status {req.status}"

                return default_result

            except ImportError:
                # Not in Brython environment, return placeholder
                default_result["error"] = "search_tools only available in browser environment"
                return default_result

        return search_tools

    @staticmethod
    def get_undoable_functions() -> Tuple[str, ...]:
        """Get the tuple of function names that support undo/redo operations.

        Defines which operations modify canvas state and can be reversed through
        the undo/redo system for user experience and error recovery. The list
        lives in tool_kinds.py with the value-returning and meta tools.

        Returns:
            tuple: Function names that support undo/redo operations
        """
        undoable: Tuple[str, ...] = UNDOABLE_TOOLS
        return undoable
