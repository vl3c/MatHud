"""
Intersection Manager for MatHud

Finds where two canvas objects meet (the find_intersections tool): segments, vectors,
circles, circle arcs, ellipses, functions, piecewise functions, parametric curves, polar
curves and polygons (triangles, rectangles, any polygon), in any mix. The geometry lives in
``utils.geometry.object_intersections``; this manager looks the objects up by name, describes them
as shapes, words the result for the AI and optionally places a point at each intersection
(one undo step).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, MutableMapping, Optional, Sequence, Tuple, cast

from drawables.undefined import refuse_undefined
from managers.construction_follower import input_values
from managers.dependency_removal import get_polygon_segments
from managers.implicit_refusals import implicit_refusal
from managers.point_placement import place_points_at
from utils.calculus.function_features.feature_report import round_report_value
from utils.geometry.followed_intersections import (
    FOLLOWED_FIGURES,
    intersection_identity,
    intersection_place,
    is_told_by_position,
)
from utils.geometry.geometry_utils import GeometryUtils
from utils.geometry.intersections.curve_shapes import FunctionShape, ParametricShape, Shape
from utils.geometry.intersections.drawn_shapes import (
    drawn_arc_shape,
    drawn_circle_shape,
    drawn_ellipse_shape,
    drawn_function_shape,
)
from utils.geometry.intersections.intersection_types import IntersectionPoint, IntersectionReport
from utils.geometry.intersections.make_shapes import line_shape, polygon_shape
from utils.geometry.object_intersections import find_object_intersections

if TYPE_CHECKING:
    from drawables.point import Point
    from view.canvas import Canvas
    from managers.drawables_container import DrawablesContainer
    from managers.point_manager import PointManager

# Container property and reported type of every kind of object that can be intersected,
# in lookup order
_OBJECT_KINDS: Tuple[Tuple[str, str], ...] = (
    ("Segments", "segment"),
    ("Vectors", "vector"),
    ("Circles", "circle"),
    ("CircleArcs", "circle_arc"),
    ("Ellipses", "ellipse"),
    ("Functions", "function"),
    ("PiecewiseFunctions", "piecewise_function"),
    ("ParametricFunctions", "parametric_function"),
    ("PolarFunctions", "polar_function"),
)
_LINE_KINDS = ("segment", "vector")
_FUNCTION_KINDS = ("function", "piecewise_function")
# Reported type of each polygon class (the polygons are looked up after the kinds above)
_POLYGON_KINDS: Dict[str, str] = {
    "Triangle": "triangle",
    "Rectangle": "rectangle",
    "Quadrilateral": "quadrilateral",
    "Pentagon": "pentagon",
    "Hexagon": "hexagon",
    "Heptagon": "heptagon",
    "Octagon": "octagon",
    "Nonagon": "nonagon",
    "Decagon": "decagon",
    "GenericPolygon": "polygon",
}


class IntersectionManager:
    """Finds the intersection points of two named canvas objects.

    Attributes:
        canvas: The Canvas (coordinate mapper for the visible range, undo manager)
        drawables: Container of all drawables, searched by name
        point_manager: Creates or reuses the points placed at intersections
    """

    def __init__(self, canvas: "Canvas", drawables: "DrawablesContainer", point_manager: "PointManager") -> None:
        self.canvas = canvas
        self.drawables = drawables
        self.point_manager = point_manager

    def find_intersections(
        self,
        object_names: Sequence[str],
        extend_lines: Optional[bool] = None,
        place_points: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Find where two objects meet.

        Segments and vectors count only between their end points unless ``extend_lines``
        makes them whole lines; a polygon is its edges (never extended). A function is searched where it is plotted: its own bounds,
        else the visible x range. With ``place_points`` a point is created at every
        intersection (an existing point there is reused); together they are one undo step.
        The created points follow both objects, except on parametric and polar curves.

        Returns:
            Dict with the object names and types, the intersections (x, y, params per
            object, tangent, and on a polygon its edges and vertex), their count, a truncated flag, overlaps (shared stretches),
            x_range when a function took part, a note when useful, and the placed point
            names when points are placed.
        """
        found = self._lookup(object_names)
        shapes = [self._shape(drawable, kind, bool(extend_lines)) for drawable, kind in found]
        report = find_object_intersections(shapes[0], shapes[1])
        result = self._result(found, shapes, report)
        notes = list(report["notes"]) + self._result_notes(found, report, bool(extend_lines), result.get("x_range"))
        if place_points and report["points"]:
            placed = place_points_at(
                self.point_manager,
                self.canvas.undo_redo_manager,
                cast(List[MutableMapping[str, Any]], report["points"]),
                "intersection",
            )
            reuse_note = placed.pop("note", None)
            result.update(placed)
            created = [point for point in report["points"] if point["point_name"] in placed["created_point_names"]]
            if created:
                notes.append(self._let_points_follow(found, created, bool(extend_lines)))
            if reuse_note:
                notes.append(str(reuse_note))
            if report["overlaps"]:
                notes.append("Overlaps are not marked with points.")
        if notes:
            result["note"] = " ".join(notes)
        return result

    # ------------------- Points that follow -------------------

    def _let_points_follow(
        self, found: Sequence[Tuple[Any, str]], placed: Sequence[IntersectionPoint], extend_lines: bool
    ) -> str:
        """Record what the new points are the intersections of; the note that says which follow."""
        staying = []
        for point in placed:
            drawable = self.point_manager.get_point_by_name(point["point_name"])
            if drawable is None or not self._let_point_follow(drawable, point, found, extend_lines):
                staying.append(point["point_name"])
        both = " and ".join(str(drawable.name) for drawable, _ in found)
        if not staying:
            return f"The created points follow {both} from now on."
        return f"{', '.join(staying)} will not follow when {both} change; find the intersections again then."

    def _let_point_follow(
        self, drawable: "Point", point: IntersectionPoint, found: Sequence[Tuple[Any, str]], extend_lines: bool
    ) -> bool:
        """Whether the point follows: it does not on a parametric or polar curve."""
        inputs: List[Any] = []
        params: Dict[str, Any] = {}
        for position, (figure, kind) in enumerate(found):
            parts = self._construction_inputs(figure, kind)
            if parts is None:
                return False
            inputs.extend(parts)
            if extend_lines and kind in _LINE_KINDS:
                params["extended"] = [*params.get("extended", []), position]
            if kind in _FUNCTION_KINDS:
                params["x_range"] = self._followed_range()
        values = input_values(inputs)
        identity = intersection_identity(values, params, (point["x"], point["y"]))
        if identity is None:
            return False
        if is_told_by_position(values):
            drawable.update_position(*intersection_place(values, identity))
        self.canvas.drawable_manager.construction_follower.add("intersection", inputs, [drawable], identity)
        return True

    @staticmethod
    def _construction_inputs(figure: Any, kind: str) -> Optional[List[Any]]:
        """An object as a construction takes it: a line by its points; None for a curve that no point follows."""
        if kind == "segment":
            return [figure.point1, figure.point2]
        if kind == "vector":
            return [figure.origin, figure.tip]
        return [figure] if figure.get_class_name() in FOLLOWED_FIGURES else None

    def _followed_range(self) -> List[float]:
        """Where a function without bounds is searched for a followed point: a view wider to both sides."""
        mapper = self.canvas.coordinate_mapper
        left, right = float(mapper.get_visible_left_bound()), float(mapper.get_visible_right_bound())
        return [2 * left - right, 2 * right - left]

    # ------------------- Lookup -------------------

    def _lookup(self, object_names: Sequence[str]) -> List[Tuple[Any, str]]:
        """The two named objects with their kinds; raises ValueError for anything else."""
        names = [str(name).strip() for name in (object_names or []) if str(name).strip()]
        if len(names) != 2:
            raise ValueError(f"Give exactly two object names to intersect; got {len(names)}.")
        if names[0] == names[1]:
            raise ValueError(f"Give two different objects to intersect; got '{names[0]}' twice.")
        found: List[Tuple[Any, str]] = []
        for name in names:
            match = self._find_object(name)
            if match is None:
                refusal = implicit_refusal(self.drawables, name, "find_intersections")
                if refusal:
                    raise ValueError(refusal)
                raise ValueError(
                    f"No segment, vector, circle, arc, ellipse, function, parametric or polar curve or polygon named "
                    f"'{name}'. Points cannot be intersected."
                )
            refuse_undefined(match[0])
            found.append(match)
        return found

    def _find_object(self, name: str) -> Optional[Tuple[Any, str]]:
        for attribute, kind in _OBJECT_KINDS:
            for drawable in getattr(self.drawables, attribute, None) or []:
                if getattr(drawable, "name", None) == name:
                    return drawable, kind
        polygon = self.drawables.get_polygon_by_name(name)
        if polygon is not None:
            return polygon, _POLYGON_KINDS.get(polygon.get_class_name(), "polygon")
        return None

    # ------------------- Shapes -------------------

    def _shape(self, drawable: Any, kind: str, extend_lines: bool) -> Shape:
        name = str(drawable.name)
        if kind == "segment":
            return line_shape(name, _xy(drawable.point1), _xy(drawable.point2), bounded=not extend_lines)
        if kind == "vector":
            return line_shape(name, _xy(drawable.origin), _xy(drawable.tip), bounded=not extend_lines)
        if kind == "circle":
            return drawn_circle_shape(drawable)
        if kind == "circle_arc":
            return drawn_arc_shape(drawable)
        if kind == "ellipse":
            return drawn_ellipse_shape(drawable)
        if kind in _FUNCTION_KINDS:
            left, right = self._function_range(drawable)
            return drawn_function_shape(drawable, left, right, self._pixels_per_unit())
        if kind in _POLYGON_KINDS.values():
            return self._polygon_shape(drawable)
        return ParametricShape(
            name,
            drawable.evaluate_x,
            drawable.evaluate_y,
            float(drawable.t_min),
            float(drawable.t_max),
            pixels_per_unit=self._pixels_per_unit(),
            parameter_name="theta" if kind == "polar_function" else "t",
            pole=(0.0, 0.0) if kind == "polar_function" else None,
        )

    @staticmethod
    def _polygon_shape(polygon: Any) -> Shape:
        """The polygon's vertices in order round it, named after its points, edges after its segments."""
        name = str(polygon.name)
        segments = [segment for segment in get_polygon_segments(polygon) if segment is not None]
        points = GeometryUtils.order_segments_into_loop(segments)
        if not points:
            raise ValueError(f"The edges of polygon '{name}' do not form a closed loop.")
        edge_names: List[str] = []
        for index, point in enumerate(points):
            following = points[(index + 1) % len(points)]
            ends = {id(point), id(following)}
            edge = next((s for s in segments if {id(s.point1), id(s.point2)} == ends), None)
            edge_names.append(str(edge.name) if edge is not None else f"{point.name}{following.name}")
        return polygon_shape(
            name,
            [(float(point.x), float(point.y)) for point in points],
            [str(point.name) for point in points],
            edge_names,
        )

    def _function_range(self, curve: Any) -> Tuple[float, float]:
        mapper = self.canvas.coordinate_mapper
        own_left = getattr(curve, "left_bound", None)
        own_right = getattr(curve, "right_bound", None)
        left = float(own_left) if own_left is not None else float(mapper.get_visible_left_bound())
        right = float(own_right) if own_right is not None else float(mapper.get_visible_right_bound())
        return (min(left, right), max(left, right))

    def _pixels_per_unit(self) -> Optional[float]:
        scale = float(getattr(self.canvas.coordinate_mapper, "scale_factor", 0.0) or 0.0)
        return scale if scale > 0.0 else None

    # ------------------- Result -------------------

    @staticmethod
    def _result(found: List[Tuple[Any, str]], shapes: List[Shape], report: IntersectionReport) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "object_names": [str(drawable.name) for drawable, _ in found],
            "object_types": [kind for _, kind in found],
            "intersections": report["points"],
            "count": report["total_found"],
            "truncated": report["truncated"],
            "overlaps": report["overlaps"],
        }
        functions = [shape for shape in shapes if isinstance(shape, FunctionShape)]
        if functions:
            left = max(shape.left for shape in functions)
            right = min(shape.right for shape in functions)
            result["x_range"] = [round_report_value(left), round_report_value(right)]
        return result

    @staticmethod
    def _result_notes(
        found: List[Tuple[Any, str]], report: IntersectionReport, extend_lines: bool, x_range: Optional[List[float]]
    ) -> List[str]:
        names = " and ".join(str(drawable.name) for drawable, _ in found)
        kinds = [kind for _, kind in found]
        notes: List[str] = []
        if report["overlaps"]:
            notes.append(f"{names} overlap (see overlaps); shared stretches are not listed as intersection points.")
        elif not report["points"] and not report["notes"]:
            where = f" for x in [{x_range[0]}, {x_range[1]}]" if x_range else ""
            notes.append(f"{names} do not intersect{where}.")
        if not report["points"] and not extend_lines and any(kind in _LINE_KINDS for kind in kinds):
            notes.append("Segments and vectors were not extended; set extend_lines to treat them as whole lines.")
        functions = [drawable for drawable, kind in found if kind in _FUNCTION_KINDS]
        if functions and (not report["points"] or any(_lacks_bounds(function) for function in functions)):
            notes.append("A function is searched only where it is plotted (its bounds, else the visible x range).")
        if report["truncated"]:
            notes.append(f"Showing the first {len(report['points'])} of {report['total_found']} intersections by x.")
        return notes


def _lacks_bounds(function: Any) -> bool:
    return getattr(function, "left_bound", None) is None or getattr(function, "right_bound", None) is None


def _xy(point: Any) -> Tuple[float, float]:
    return (float(point.x), float(point.y))
