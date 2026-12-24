"""Puts a saved workspace state back on the canvas."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Tuple

from managers.plot_kinds import PLOT_KINDS
from managers.polygon_type import PolygonType
from managers.redraw import settle_constructions
from workspace.restore.colored_areas import (
    restore_bounded_area,
    restore_closed_shape_area,
    restore_inequality_area,
)
from workspace.restore.constructions import restore_construction, restore_locus_curve
from workspace.restore.curves import (
    restore_circle,
    restore_circle_arc,
    restore_ellipse,
    restore_function,
    restore_implicit_curve,
    restore_parametric_function,
    restore_piecewise_function,
    restore_polar_function,
)
from workspace.restore.datasets import restore_dataset
from workspace.restore.graphs import restore_directed_graph, restore_tree, restore_undirected_graph
from workspace.restore.lines import reapply_segment_color, restore_angle, restore_segment, restore_vector
from workspace.restore.plots import plot_restorer
from workspace.restore.points import (
    restore_defined_point,
    restore_label,
    restore_parameter,
    restore_plain_point,
)
from workspace.restore.polygons import ordered_polygon_restorer, restore_rectangle, restore_triangle
from workspace.restore.saved_item import SavedItem
from workspace.restore.saved_view import restore_saved_view

if TYPE_CHECKING:
    from view.canvas import Canvas

RestoreFunction = Callable[["Canvas", SavedItem], None]

# The saved lists and what restores one of their items, in the order they run: a drawable
# comes after everything it is built on. A restore function raises when an item cannot come back.
RESTORE_STEPS: Tuple[Tuple[str, RestoreFunction], ...] = (
    ("Datasets", restore_dataset),
    # Parameters first: restoring a function or a defined point evaluates them.
    ("Parameters", restore_parameter),
    ("Points", restore_plain_point),
    ("Points", restore_defined_point),
    ("Labels", restore_label),
    ("Segments", restore_segment),
    ("Vectors", restore_vector),
    ("Triangles", restore_triangle),
    ("Rectangles", restore_rectangle),
    ("Quadrilaterals", ordered_polygon_restorer(PolygonType.QUADRILATERAL)),
    ("Pentagons", ordered_polygon_restorer(PolygonType.PENTAGON)),
    ("Hexagons", ordered_polygon_restorer(PolygonType.HEXAGON)),
    ("Heptagons", ordered_polygon_restorer(PolygonType.HEPTAGON)),
    ("Octagons", ordered_polygon_restorer(PolygonType.OCTAGON)),
    ("Nonagons", ordered_polygon_restorer(PolygonType.NONAGON)),
    ("Decagons", ordered_polygon_restorer(PolygonType.DECAGON)),
    ("GenericPolygons", ordered_polygon_restorer(PolygonType.GENERIC)),
    ("UndirectedGraphs", restore_undirected_graph),
    ("DirectedGraphs", restore_directed_graph),
    ("Trees", restore_tree),
    ("Segments", reapply_segment_color),
    ("Circles", restore_circle),
    ("CircleArcs", restore_circle_arc),
    ("Ellipses", restore_ellipse),
    ("Functions", restore_function),
    ("PiecewiseFunctions", restore_piecewise_function),
    ("ParametricFunctions", restore_parametric_function),
    ("PolarFunctions", restore_polar_function),
    ("ImplicitCurves", restore_implicit_curve),
    ("InequalityColoredAreas", restore_inequality_area),
    ("ClosedShapeColoredAreas", restore_closed_shape_area),
    ("FunctionsBoundedColoredAreas", restore_bounded_area),
    ("SegmentsBoundedColoredAreas", restore_bounded_area),
    ("FunctionSegmentBoundedColoredAreas", restore_bounded_area),
    # Nothing saves ColoredAreas or Plots today, but older files may hold them.
    ("ColoredAreas", restore_bounded_area),
    *((kind.bucket, plot_restorer(kind)) for kind in PLOT_KINDS),
    ("Angles", restore_angle),
    # Last, once everything they place and depend on is there.
    ("Constructions", restore_construction),
    ("LocusCurves", restore_locus_curve),
)

# Every list in a saved state that the restore reads. Bars are rebuilt from their plots. A saved
# list missing here is skipped and reported (server_tests/test_drawable_wiring.py keeps it complete).
RESTORED_BUCKETS = frozenset(bucket for bucket, _ in RESTORE_STEPS) | {"Bars", "computations"}

_PROBLEMS_LISTED = 5
_WORKSPACE_TOOLS = ("list_workspaces", "save_workspace", "load_workspace")


class CanvasRestorer:
    """Replaces what is on a canvas with a saved state, and keeps what could not be restored."""

    def __init__(self, canvas: "Canvas") -> None:
        self.canvas = canvas
        self.problems: List[str] = []

    def restore(self, state: Dict[str, Any]) -> List[str]:
        """Clear the canvas and rebuild the saved state on it, as one undo step.

        Returns what could not be (fully) restored, one text per saved item; empty when all came back.
        """
        self.problems = []
        self.canvas.begin_undo_batch()
        try:
            self._report_unknown_lists(state)
            self.canvas.clear()
            self._restore_view(state)
            self._restore_coordinate_system(state)
            for bucket, restore_item in RESTORE_STEPS:
                self._restore_items(bucket, state.get(bucket), restore_item)
            self._settle()
            self._draw()
            self._restore_computations(state)
        finally:
            self.canvas.end_undo_batch()
        return self.problems

    def _report(self, problem: str) -> None:
        print(f"Warning: Could not restore {problem}")
        self.problems.append(problem)

    def _report_unknown_lists(self, state: Dict[str, Any]) -> None:
        for key in unknown_lists(state):
            self._report(f"{len(state[key])} {key} (this version does not know them)")

    def _restore_view(self, state: Dict[str, Any]) -> None:
        """The zoom and pan, before the objects: labels and curves read the zoom level."""
        try:
            restore_saved_view(self.canvas, state)
        except Exception as exc:
            self._report(f"the zoom and pan ({exc})")

    def _restore_coordinate_system(self, state: Dict[str, Any]) -> None:
        """The coordinate system (cartesian for older saves without one) and the Cartesian grid's visibility."""
        try:
            coordinate_systems = self.canvas.coordinate_system_manager
            coordinate_systems.set_state({"mode": "cartesian"})
            if state.get("coordinate_system"):
                coordinate_systems.set_state(state["coordinate_system"])
            # Every save stores the Cartesian grid's visibility as the top-level "visible" flag.
            if isinstance(state.get("visible"), bool):
                self.canvas.cartesian2axis.visible = state["visible"]
        except Exception as exc:
            self._report(f"the coordinate system ({exc})")

    def _restore_items(self, bucket: str, items: Any, restore_item: RestoreFunction) -> None:
        """Restore each saved item on its own, so one bad item never aborts the rest of the restore."""
        for item in items or []:
            try:
                restore_item(self.canvas, item)
            except Exception as exc:
                name = item.get("name", "") if isinstance(item, dict) else ""
                self._report(f"'{name}' in {bucket} ({exc})")

    def _settle(self) -> None:
        """Hide what the constructions do not place now; the model did not cause it, so no notes."""
        settle_constructions(self.canvas, live=True)

    def _draw(self) -> None:
        if self.canvas.draw_enabled:
            try:
                self.canvas.draw()
            except Exception as exc:
                print(f"Warning: Could not draw the restored workspace: {exc}")

    def _restore_computations(self, state: Dict[str, Any]) -> None:
        for computation in state.get("computations") or []:
            if not computation["expression"].startswith(_WORKSPACE_TOOLS):
                self.canvas.add_computation(computation["expression"], computation["result"])


def unknown_lists(state: Dict[str, Any]) -> List[str]:
    """Non-empty lists in a saved state that no restore step reads."""
    return [key for key, value in state.items() if isinstance(value, list) and value and key not in RESTORED_BUCKETS]


def describe_problems(problems: List[str]) -> str:
    """One sentence on what a restore left out, naming the first few items."""
    listed = "; ".join(problems[:_PROBLEMS_LISTED])
    more = len(problems) - _PROBLEMS_LISTED
    return f"could not fully restore {listed}{f'; and {more} more' if more > 0 else ''}."
