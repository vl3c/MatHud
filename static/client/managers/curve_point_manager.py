"""
Curve Point Manager for MatHud

Places points that stay on a curve (create_point_on_curve): on a function, a parametric or polar
curve, a circle, an arc, an ellipse, a segment or a vector.

Such a point is an ordinary point placed by a construction (utils/geometry/points_on_curves.py,
managers/construction_follower.py). It keeps its parameter while the curve changes, moves along the
curve with a slider that gives the parameter, and slides along it when it is moved itself.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

from constants import default_color
from drawables.construction import Construction
from drawables.undefined import refuse_undefined
from expressions.parameter_expressions import read_definition
from managers.construction_follower import describe_construction
from managers.implicit_refusals import implicit_refusal
from managers.redraw import redraw_if_enabled
from utils.geometry.constructions import compute_construction, input_values
from utils.geometry.intersections.drawn_shapes import POLYGON_CLASSES
from utils.geometry.points_on_curves import GRAPHS, POINT_CURVES, place_on_curve, slid_parameter

if TYPE_CHECKING:
    from view.canvas import Canvas
    from drawables.point import Point
    from managers.construction_follower import ConstructionFollower
    from managers.drawable_manager import DrawableManager
    from managers.drawables_container import DrawablesContainer
    from managers.point_manager import PointManager

POINT_ON_CURVE = "point_on_curve"
# How far (relative to its coordinates) a point given with a few decimals is off a curve it is on
_ROUNDED = 1e-2


class CurvePointManager:
    """Creates the points that stay on a curve, each one undo step."""

    def __init__(
        self,
        canvas: "Canvas",
        drawables: "DrawablesContainer",
        point_manager: "PointManager",
        drawable_manager: "DrawableManager",
    ) -> None:
        self.canvas: "Canvas" = canvas
        self.drawables: "DrawablesContainer" = drawables
        self.point_manager: "PointManager" = point_manager
        self.drawable_manager: "DrawableManager" = drawable_manager

    @property
    def follower(self) -> "ConstructionFollower":
        return self.drawable_manager.construction_follower

    def create_point_on_curve(
        self,
        curve_name: str,
        parameter: Union[float, str],
        name: Optional[str] = None,
        color: Optional[str] = None,
    ) -> "Point":
        """Create a point that stays on a curve, or put a point that is there already on it.

        Args:
            curve_name: Name of the function, parametric or polar curve, circle, arc, ellipse,
                segment or vector
            parameter: Its place on the curve: x for functions, t for parametric curves, θ for polar
                curves, the angle in radians for circles, arcs and ellipses, and 0 to 1 from the
                first end of a segment to the second. A number, or an expression in parameters
                such as "a"
            name: Optional name. The name of a point that is on this curve moves that point, and
                the name of a free point attaches it
            color: Optional color

        Returns:
            The point

        Raises:
            ValueError: If there is no such curve, it has no point there, or the point of that name
                cannot be put on it
        """
        inputs = self._curve_inputs(str(curve_name or "").strip())
        definition = read_definition(parameter, "parameter")
        params: Dict[str, Any] = {"parameter": definition.expression or definition.value}
        try:
            [(x, y)] = compute_construction(POINT_ON_CURVE, input_values(inputs), params)
        except ValueError as exc:
            raise ValueError(f"There is no point of '{curve_name}' there: {exc}.")
        named = self.point_manager.get_point_by_name(str(name or "").strip()) if name else None
        present = self.follower.find(POINT_ON_CURVE, inputs, params) if not name else self._record_on(named, inputs)
        if present is not None:
            return self._put(present, inputs, params, color)
        if named is not None:
            return self._attach(named, curve_name, inputs, params, (x, y), color)
        point = self.point_manager.create_point(
            x, y, name=name or "", color=color or default_color, extra_graphics=False, distinct=True
        )
        record = self.follower.add(POINT_ON_CURVE, inputs, [point], params)
        self.follower.note(f"{point.name} ({x:.6g}, {y:.6g}) is {describe_construction(record)}.")
        return point

    def completed_place(self, point: "Point", x: Optional[float], y: Optional[float]) -> Tuple[float, float]:
        """Where a point on a curve is asked to go when only one coordinate is given.

        Raises:
            ValueError: If the curve does not say the other one
        """
        record = self.follower.record_placing(point)
        if record is None or record.op != POINT_ON_CURVE:
            raise ValueError("Updating a point position requires both x and y coordinates.")
        curve = record.inputs[0]
        is_graph = curve.get_class_name() in GRAPHS
        if x is None and is_graph:
            raise ValueError(
                f"Point '{point.name}' is on the graph of '{curve.name}': give new_x, which decides where it goes."
            )
        if x is None or not is_graph:
            raise ValueError(
                f"Point '{point.name}' is on a curve: give both new_x and new_y, and it goes nearest to them."
            )
        [place] = compute_construction(POINT_ON_CURVE, [curve], {"parameter": x})
        return place[0], place[1]

    def _record_on(self, point: Optional["Point"], inputs: List[Any]) -> Optional[Construction]:
        """The record that keeps the point on this curve, if there is one."""
        record = None if point is None else self.follower.record_placing(point)
        if record is None or record.op != POINT_ON_CURVE:
            return None
        same_curve = {id(part) for part in record.inputs} == {id(part) for part in inputs}
        return record if same_curve else None

    def _put(self, record: Construction, inputs: List[Any], params: Dict[str, Any], color: Optional[str]) -> "Point":
        """Give a point on the curve its new place; nothing is done when it is there already."""
        point: "Point" = record.outputs[0]
        turned = [id(part) for part in record.inputs] != [id(part) for part in inputs]
        if turned or record.params != params or (color and color != point.color):
            self.canvas.undo_redo_manager.archive()
            record.inputs, record.params = inputs, params  # the ends of a segment may be the other way round
            record.placed = record.output_values()  # an earlier move in the same batch does not count
            if color:
                point.update_color(color)
            redraw_if_enabled(self.canvas)
        return point

    def _attach(
        self,
        point: "Point",
        curve_name: str,
        inputs: List[Any],
        params: Dict[str, Any],
        place: Tuple[float, float],
        color: Optional[str],
    ) -> "Point":
        """Put a free point on the curve.

        Raises:
            ValueError: If something else decides where it is, or moving it there would change other
                objects, which the call may not have meant
        """
        self._refuse_to_attach(point, curve_name, inputs)
        self.canvas.undo_redo_manager.archive()
        if color:
            point.update_color(color)
        point.update_position(*place)
        record = self.follower.attach(POINT_ON_CURVE, inputs, point, params)
        self.follower.note(f"{point.name} ({place[0]:.6g}, {place[1]:.6g}) is now {describe_construction(record)}.")
        self.drawable_manager.parameter_manager.refresh_segments_on({id(point)})
        redraw_if_enabled(self.canvas)
        return point

    def _refuse_to_attach(self, point: "Point", curve_name: str, inputs: List[Any]) -> None:
        other = "Give another name to create a new point."
        if any(part is point or self.follower.depends_on(part, point) for part in inputs):
            raise ValueError(f"'{curve_name}' is built on {point.name}, so that point cannot be on it. {other}")
        if point.has_definition:
            raise ValueError(f"{point.name} is defined by parameters already. {other}")
        record = self.follower.record_placing(point)
        if record is not None:
            raise ValueError(f"{point.name} is {describe_construction(record)} already. {other}")
        if not self._is_on(point, inputs) and self.point_manager.is_used(point):
            raise ValueError(
                f"{point.name} is there already and other objects are built on it. To put it on '{curve_name}', first "
                f"move it there with translate_object and then call this again. {other}"
            )

    @staticmethod
    def _is_on(point: "Point", inputs: List[Any]) -> bool:
        """Whether the point is on the curve already, but for rounding."""
        values, here = input_values(inputs), (point.x, point.y)
        try:
            x, y = place_on_curve(values, slid_parameter(values, here, 0.0))
        except ValueError:
            return False
        return bool(math.hypot(x - point.x, y - point.y) <= _ROUNDED * max(1.0, abs(x), abs(y)))

    def _curve_inputs(self, name: str) -> List[Any]:
        """The curve of that name as a construction takes it: a drawable, or the ends of a segment.

        Raises:
            ValueError: If there is none, it is hidden, or a point cannot stay on it
        """
        for class_name in POINT_CURVES:
            for curve in self.drawables.get_by_class_name(class_name):
                if curve.name == name:
                    refuse_undefined(curve)
                    return [curve]
        segment = self.drawable_manager.segment_manager.get_segment_by_name(name)
        if segment is None:
            segment = next((vector.segment for vector in self.drawables.Vectors if vector.name == name), None)
        if segment is not None:
            refuse_undefined(segment, name)
            return [segment.point1, segment.point2]
        for other in self.drawables.Segments:
            if name == f"{other.point2.name}{other.point1.name}":  # BA, for the segment AB: from B to A
                refuse_undefined(other, name)
                return [other.point2, other.point1]
        raise ValueError(self._refusal(name))

    def _refusal(self, name: str) -> str:
        for drawable in self.drawables.get_all():
            if drawable.name == name and drawable.get_class_name() in POLYGON_CLASSES:
                corners = [str(point.name) for point in drawable.get_vertices()]
                return f"'{name}' is a polygon: name one of its sides, such as {corners[0]}{corners[1]}."
        return (
            implicit_refusal(self.drawables, name, "create_point_on_curve")
            or f"Curve '{name}' not found; it can be a function, a parametric or polar curve, a circle, an arc, "
            "an ellipse, a segment or a vector."
        )
