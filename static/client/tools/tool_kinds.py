"""Which kind each AI tool is, kept in pure Python so server tests can import it.

Every tool in ``server/functions_definitions.py`` sits on exactly one list
(``server_tests/test_tool_wiring.py`` checks it):
- ``UNDOABLE_TOOLS`` change the canvas; a tool batch containing one is one undo step,
  and their results are reported with a standard success message.
- ``VALUE_TOOLS`` compute a value the model must see. Some also draw (``fit_regression``
  plots its curve and data, the data plots draw a histogram, box or scatter plot,
  ``find_function_features`` and ``find_intersections`` may place points); those group
  their changes into an undo step of their own.
- ``META_TOOLS`` act on the history, workspaces or tests rather than on the canvas
  content, or show an explanation over it: they are not undoable, and their results are not computations.
"""

from __future__ import annotations

from typing import Dict, Tuple

# Tools that put existing objects elsewhere. The model writes a batch of them knowing the drawing
# before it, so constructed objects follow after the last move (ResultProcessor). The update
# tools count only when the call gives coordinates.
MOVING_TOOLS: Tuple[str, ...] = (
    "translate_object",
    "rotate_object",
    "reflect_object",
    "scale_object",
    "shear_object",
    "update_point",
    "update_circle",
)

# Undoable tools that change how the drawing is seen, not the drawing
VIEW_TOOLS: Tuple[str, ...] = ("reset_canvas", "zoom", "set_coordinate_system", "set_grid_visible")

UNDOABLE_TOOLS: Tuple[str, ...] = (
    # Canvas operations that modify state
    "clear_canvas",
    "reset_canvas",
    "zoom",
    "set_coordinate_system",
    "set_grid_visible",
    "delete_object",
    # Point operations
    "create_point",
    "update_point",
    # Segment operations
    "create_segment",
    "update_segment",
    # Vector operations
    "create_vector",
    "update_vector",
    # Polygon operations
    "create_polygon",
    "update_polygon",
    # Circle operations
    "create_circle",
    "update_circle",
    # Circle arc operations
    "create_circle_arc",
    "update_circle_arc",
    # Ellipse operations
    "create_ellipse",
    "update_ellipse",
    # Label operations
    "create_label",
    "update_label",
    # Function operations
    "draw_function",
    "update_function",
    # Piecewise function operations
    "draw_piecewise_function",
    "update_piecewise_function",
    # Parametric function operations
    "draw_parametric_function",
    "update_parametric_function",
    # Polar function operations
    "draw_polar_function",
    "update_polar_function",
    # Implicit curves and inequality regions
    "draw_implicit_curve",
    "update_implicit_curve",
    "shade_inequality",
    # Points on curves, tangent and normal line operations
    "create_point_on_curve",
    "trace_locus",
    "draw_tangent_line",
    "draw_normal_line",
    # Geometric construction operations
    "construct_midpoint",
    "construct_perpendicular_bisector",
    "construct_perpendicular_from_point",
    "construct_angle_bisector",
    "construct_parallel_line",
    "construct_circumcircle",
    "construct_incircle",
    # Object transformations
    "translate_object",
    "rotate_object",
    "reflect_object",
    "scale_object",
    "shear_object",
    # Colored area operations
    "create_colored_area",
    "create_region_colored_area",
    "update_colored_area",
    # Graph operations
    "generate_graph",
    # Plot operations
    "plot_distribution",
    "plot_bars",
    # Angle operations
    "create_angle",
    "update_angle",
)

VALUE_TOOLS: Tuple[str, ...] = (
    "get_current_canvas_state",
    "find_function_features",
    "evaluate_expression",
    "evaluate_linear_algebra_expression",
    "convert",
    "limit",
    "derive",
    "integrate",
    "numeric_integrate",
    "arc_length",
    "simplify",
    "expand",
    "factor",
    "solve",
    "solve_system_of_equations",
    "solve_numeric",
    "check_steps",
    "taylor_polynomial",
    "analyze_graph",
    "inspect_relation",
    "find_intersections",
    "fit_regression",
    "compute_descriptive_statistics",
    "plot_histogram",
    "plot_box",
    "plot_scatter",
    "plot_sequence",
    "plot_cobweb",
    "compute_distribution",
    "hypothesis_test",
    "confidence_interval",
    "chi_squared_test",
    "calculate_area",
    "convert_coordinates",
    # Their results (value, range, users, notes) are for the model; each is one undo step
    "set_parameter",
    "animate_parameter",
    # Their results (rows, figures, how a table was read) are for the model; each edit is one undo step
    "create_dataset",
    "read_dataset",
    "update_dataset",
    "compute_column",
    "search_tools",
)

# Value tools that can change the canvas: a tool batch holding one is one undo step, as a
# batch holding an undoable tool is (their own undo grouping then nests in the batch's).
DRAWING_VALUE_TOOLS: Tuple[str, ...] = (
    "find_function_features",
    "find_intersections",
    "fit_regression",
    "plot_histogram",
    "plot_box",
    "plot_scatter",
    "plot_sequence",
    "plot_cobweb",
)

META_TOOLS: Tuple[str, ...] = (
    "undo",
    "redo",
    "run_tests",
    "list_workspaces",
    "save_workspace",
    "load_workspace",
    "delete_workspace",
    "show_explanation",
)

# The arguments that name a call in its result, for tools whose others are long: the model wrote them itself
RESULT_KEY_ARGUMENTS: Dict[str, Tuple[str, ...]] = {"show_explanation": ("title",)}
