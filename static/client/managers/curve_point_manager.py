"""
Curve Point Manager for MatHud

Places points that stay on a curve (create_point_on_curve): on a function, a parametric or polar
curve, a circle, an arc, an ellipse, a segment or a vector.

Such a point is an ordinary point placed by a construction (utils/geometry/points_on_curves.py,
managers/construction_follower.py). It keeps its parameter while the curve changes, moves along the
curve with a slider that gives the parameter, and slides along it when it is moved itself.
"""

from __future__ import annotations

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
from utils.geometry.points_on_curves import GRAPHS, POINT_CURVES

if TYPE_CHECKING:
    from view.canvas import Canvas
    from drawables.point import Point
    from managers.construction_follower import ConstructionFollower
    from managers.drawable_manager import DrawableManager
    from managers.drawables_container import DrawablesContainer
    from managers.point_manager import PointManager

POINT_ON_CURVE = "point_on_curve"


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
        """Create a point that stays on a curve, or give one that is on it already another place.

        Args:
            curve_name: Name of the function, parametric or polar curve, circle, arc, ellipse,
                segment or vector
            parameter: Its place on the curve: x for functions, t for parametric curves, θ for polar
                curves, the angle in radians for circles, arcs and ellipses, and 0 to 1 from the
                first end of a segment to the second. A number, or an expression in parameters
                such as "a"
            name: Optional name; the name of a point on this curve moves that point
            color: Optional color

        Returns:
            The point

        Raises:
            ValueError: If there is no such curve, or it has no point there
        """
        inputs = self._curve_inputs(str(curve_name or "").strip())
        definition = read_definition(parameter, "parameter")
        params: Dict[str, Any] = {"parameter": definition.expression or definition.value}
        try:
            [(x, y)] = compute_construction(POINT_ON_CURVE, input_values(inputs), params)
        except ValueError as exc:
            raise ValueError(f"There is no point of '{curve_name}' there: {exc}.")
        present = self._present_point(inputs, params, str(name or "").strip())
        if present is not None:
            return self._put(present, params, color)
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
        if x is None or curve.get_class_name() not in GRAPHS:
            raise ValueError(
                f"Point '{point.name}' is on a curve: give both new_x and new_y, and it goes nearest to them."
            )
        [place] = compute_construction(POINT_ON_CURVE, [curve], {"parameter": x})
        return place[0], place[1]

    def _present_point(self, inputs: List[Any], params: Dict[str, Any], name: str) -> Optional[Construction]:
        """The record of the point that the call means, if it is there already.

        The point of that name on this curve; without a name, one at the same parameter.
        """
        if not name:
            return self.follower.find(POINT_ON_CURVE, inputs, params)
        point = self.point_manager.get_point_by_name(name)
        record = None if point is None else self.follower.record_placing(point)
        if record is None or record.op != POINT_ON_CURVE:
            return None
        same_curve = [id(part) for part in record.inputs] == [id(part) for part in inputs]
        return record if same_curve else None

    def _put(self, record: Construction, params: Dict[str, Any], color: Optional[str]) -> "Point":
        """Give a point on the curve its new place; nothing is done when it is there already."""
        point: "Point" = record.outputs[0]
        if record.params != params or (color and color != point.color):
            self.canvas.undo_redo_manager.archive()
            record.params = params
            if color:
                point.update_color(color)
            redraw_if_enabled(self.canvas)
        return point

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
