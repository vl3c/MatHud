"""
Geometric Construction Manager for MatHud

The construction tools: midpoints, perpendicular and angle bisectors, perpendiculars,
parallels, circumcircles and incircles.

Each places ordinary points, segments and circles where a formula puts them
(utils/geometry/constructions.py) and leaves a construction record, so that they follow the
points they were constructed from (managers/construction_follower.py).
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from constants import default_color
from drawables.undefined import refuse_undefined
from managers.construction_follower import input_values
from managers.redraw import redraw_if_enabled
from utils.geometry.constructions import DEFAULT_CONSTRUCTION_LENGTH, Values, compute_construction
from utils.geometry.points import EPSILON

if TYPE_CHECKING:
    from view.canvas import Canvas
    from managers.construction_follower import ConstructionFollower
    from managers.drawables_container import DrawablesContainer
    from managers.point_manager import PointManager
    from managers.segment_manager import SegmentManager
    from managers.angle_manager import AngleManager
    from managers.drawable_dependency_manager import DrawableDependencyManager
    from managers.drawable_manager import DrawableManager
    from name_generator.drawable import DrawableNameGenerator
    from drawables.point import Point
    from drawables.segment import Segment
    from drawables.angle import Angle
    from drawables.circle import Circle

# A name that circles and area expressions accept
_PLAIN_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*$")


class ConstructionManager:
    """Manages the construction tools, each one undo step.

    A construction always makes new points, even where another point is: the midpoint of the
    base and the foot of the height of an isosceles triangle part when a corner moves. Asking
    for the same construction again gives the objects it made before.

    Attributes:
        canvas: Reference to the parent Canvas instance
        drawables: Container for all drawable objects
        point_manager: Manager for creating point drawables
        segment_manager: Manager for creating segment drawables
        angle_manager: Manager for looking up angle drawables
        name_generator: Generates unique names for drawables
        dependency_manager: Tracks object dependencies
        drawable_manager: The main DrawableManager, to reach other managers
    """

    def __init__(
        self,
        canvas: "Canvas",
        drawables: "DrawablesContainer",
        point_manager: "PointManager",
        segment_manager: "SegmentManager",
        angle_manager: "AngleManager",
        name_generator: "DrawableNameGenerator",
        dependency_manager: "DrawableDependencyManager",
        drawable_manager: "DrawableManager",
    ) -> None:
        self.canvas: "Canvas" = canvas
        self.drawables: "DrawablesContainer" = drawables
        self.point_manager: "PointManager" = point_manager
        self.segment_manager: "SegmentManager" = segment_manager
        self.angle_manager: "AngleManager" = angle_manager
        self.name_generator: "DrawableNameGenerator" = name_generator
        self.dependency_manager: "DrawableDependencyManager" = dependency_manager
        self.drawable_manager: "DrawableManager" = drawable_manager

    @property
    def follower(self) -> "ConstructionFollower":
        return self.drawable_manager.construction_follower

    # ------------------- What the names mean -------------------

    def _get_point(self, name: str) -> "Point":
        """The point of that name; ValueError when there is none or it is hidden."""
        point = self.point_manager.get_point_by_name(name)
        if point is None:
            raise ValueError(f"Point '{name}' not found")
        refuse_undefined(point)
        return point

    def _get_segment(self, name: str) -> "Segment":
        """The segment of that name; ValueError when there is none or it is hidden."""
        segment = self.segment_manager.get_segment_by_name(name)
        if segment is None:
            raise ValueError(f"Segment '{name}' not found")
        refuse_undefined(segment)
        return segment

    def _get_angle(self, name: str) -> "Angle":
        """The angle of that name; ValueError when there is none or it is hidden."""
        angle = self.angle_manager.get_angle_by_name(name)
        if angle is None:
            raise ValueError(f"Angle '{name}' not found")
        refuse_undefined(angle)
        return angle

    def _corners(self, triangle_name: str) -> List["Point"]:
        """The three corners of a triangle; ValueError when it is not there or a corner is hidden."""
        triangle: Any = self.drawables.get_triangle_by_name(triangle_name)
        if triangle is None:
            raise ValueError(f"Triangle '{triangle_name}' not found")
        corners = list(triangle.get_vertices())
        if len(corners) != 3:
            raise ValueError(f"Triangle '{triangle_name}' does not have exactly 3 vertices")
        for corner in corners:
            refuse_undefined(corner)
        return corners

    @staticmethod
    def _resolve_length(length: Optional[float]) -> float:
        """The requested construction length, or the default; it must be a positive number."""
        value = float(DEFAULT_CONSTRUCTION_LENGTH if length is None else length)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"length must be a positive number, got {length}")
        return value

    @staticmethod
    def _require_two_places(segment: "Segment") -> None:
        if (segment.point1.x, segment.point1.y) == (segment.point2.x, segment.point2.y):
            raise ValueError(f"Degenerate segment '{segment.name}': endpoints coincide")

    @staticmethod
    def _require_point_off_line(point: "Point", segment: "Segment", foot: Values) -> None:
        """Raise when the point lies on the segment's line, relative to the segment's scale."""
        distance = math.hypot(point.x - foot[0], point.y - foot[1])
        scale = max(
            math.hypot(segment.point2.x - segment.point1.x, segment.point2.y - segment.point1.y),
            math.hypot(point.x - segment.point1.x, point.y - segment.point1.y),
        )
        if distance <= EPSILON * scale:
            raise ValueError(
                f"Point '{point.name}' lies on the line through segment '{segment.name}', so the perpendicular "
                "from it would have zero length; use a point off that line."
            )

    # ------------------- Placing -------------------

    @staticmethod
    def _compute(op: str, inputs: Sequence[Any], params: Dict[str, Any]) -> List[Values]:
        """Where the construction puts its objects now.

        Raises:
            ValueError: If it does not exist for these points
        """
        try:
            return list(compute_construction(op, input_values(inputs), params))
        except ValueError as exc:
            raise ValueError(f"There is no {op.replace('_', ' ')} here: {exc}.")

    def _in_one_step(self, build: Callable[[], Any]) -> Any:
        """Run build, which makes several objects, as one undo step; undo what it did if it fails."""
        undo_manager = self.canvas.undo_redo_manager
        baseline_state = undo_manager.capture_state()
        undo_manager.suspend_archiving()
        try:
            result = build()
            undo_manager.push_undo_state(baseline_state)
            redraw_if_enabled(self.canvas)
            return result
        except Exception:
            undo_manager.restore_state(baseline_state, redraw=self.canvas.draw_enabled)
            raise
        finally:
            undo_manager.resume_archiving()

    def _new_point(self, place: Values, name: str, color: Optional[str] = None) -> "Point":
        """A new point for a construction, even where another one is, which the result then mentions."""
        occupant = self.point_manager.get_point(place[0], place[1])
        point = self.point_manager.create_point(
            place[0], place[1], name=name, color=color, extra_graphics=False, distinct=True
        )
        if occupant is not None:
            self.follower.note(f"{point.name} is a point of its own, at the same place as {occupant.name} now.")
        return point

    def _new_segment(self, start: "Point", end: "Point", color: str) -> "Segment":
        """The segment between two points of a construction, and the triangles it completes."""
        segment = self.segment_manager.create_segment_from_points(start, end, color=color)
        self.drawable_manager.polygon_manager.create_triangles_from_segments()
        return segment

    def _end_names(self, segment_name: Optional[str], start: Optional["Point"] = None) -> List[str]:
        """The names a requested segment name gives its ends, "" where it gives none.

        With an end that exists already (start), the other end's name is returned alone.
        """
        names = list(self.name_generator.split_point_names(segment_name, 2)) if segment_name else ["", ""]
        if start is None:
            return names
        return [names[0] if names[1] == start.name else names[1]]

    # ------------------- The constructions -------------------

    def create_midpoint(
        self,
        p1_name: Optional[str] = None,
        p2_name: Optional[str] = None,
        *,
        segment_name: Optional[str] = None,
        name: Optional[str] = None,
        color: Optional[str] = None,
    ) -> "Point":
        """Create a point at the midpoint of two points or a segment.

        Either provide ``p1_name`` and ``p2_name``, or ``segment_name``.

        Args:
            p1_name: Name of the first point
            p2_name: Name of the second point
            segment_name: Name of the segment (alternative to point names)
            name: Optional name for the created midpoint
            color: Optional color for the midpoint

        Returns:
            The created Point drawable

        Raises:
            ValueError: If neither points nor segment specified, or not found
        """
        inputs = self._two_points(p1_name, p2_name, segment_name)
        existing = self.follower.find("midpoint", inputs, {})
        if existing is not None:
            return existing.outputs[0]
        place = self._compute("midpoint", inputs, {})[0]
        point = self._new_point(place, name or "", color or default_color)  # archives for undo
        self.follower.add("midpoint", inputs, [point], {})
        return point

    def _two_points(self, p1_name: Optional[str], p2_name: Optional[str], segment_name: Optional[str]) -> List["Point"]:
        if segment_name:
            segment = self._get_segment(segment_name)
            return [segment.point1, segment.point2]
        if not (p1_name and p2_name):
            raise ValueError("Provide either 'segment_name' or both 'p1_name' and 'p2_name'")
        points = [self._get_point(p1_name), self._get_point(p2_name)]
        if points[0] is points[1]:
            raise ValueError(f"Give two different points; both are '{p1_name}'")
        return points

    def create_perpendicular_bisector(
        self,
        segment_name: str,
        *,
        length: Optional[float] = None,
        name: Optional[str] = None,
        color: Optional[str] = None,
    ) -> "Segment":
        """Create a segment that is the perpendicular bisector of a given segment.

        The resulting segment passes through the midpoint and is perpendicular
        to the original segment.

        Args:
            segment_name: Name of the segment to bisect
            length: Total length of the bisector segment (default: 6.0)
            name: Optional name for the created segment
            color: Optional color for the segment

        Returns:
            The created Segment drawable

        Raises:
            ValueError: If segment not found
        """
        segment = self._get_segment(segment_name)
        self._require_two_places(segment)
        params = {"length": self._resolve_length(length)}
        return self.construct_line(
            "perpendicular_bisector", [segment.point1, segment.point2], params, name, color or segment.color
        )

    def create_parallel_line(
        self,
        segment_name: str,
        point_name: str,
        *,
        length: Optional[float] = None,
        name: Optional[str] = None,
        color: Optional[str] = None,
    ) -> "Segment":
        """Create a segment through a point, parallel to a given segment.

        The resulting segment is centered on the given point and has the
        same slope as the reference segment.

        Args:
            segment_name: Name of the reference segment
            point_name: Name of the point the parallel line passes through
            length: Total length of the parallel segment (default: 6.0)
            name: Optional name for the created segment
            color: Optional color for the segment

        Returns:
            The created Segment drawable

        Raises:
            ValueError: If segment or point not found
        """
        segment = self._get_segment(segment_name)
        point = self._get_point(point_name)
        self._require_two_places(segment)
        inputs = [point, segment.point1, segment.point2]
        params = {"length": self._resolve_length(length)}
        return self.construct_line("parallel_line", inputs, params, name, color or segment.color)

    def construct_line(
        self,
        op: str,
        inputs: Sequence[Any],
        params: Dict[str, Any],
        name: Optional[str],
        color: str,
    ) -> "Segment":
        """A segment both of whose ends the construction places, or the one it placed before.

        Raises:
            ValueError: If the construction does not exist here
        """
        existing = self.follower.find(op, inputs, params)
        segment = self.segment_manager.get_segment_by_points(*existing.outputs) if existing is not None else None
        if segment is not None:
            return segment
        places = self._compute(op, inputs, params)

        def build() -> "Segment":
            if existing is not None:
                return self._new_segment(existing.outputs[0], existing.outputs[1], color)
            names = self._end_names(name)
            ends = [self._new_point(place, end_name) for place, end_name in zip(places, names)]
            self.follower.add(op, inputs, ends, params)
            return self._new_segment(ends[0], ends[1], color)

        return self._in_one_step(build)

    def create_perpendicular_from_point(
        self,
        point_name: str,
        segment_name: str,
        *,
        name: Optional[str] = None,
        color: Optional[str] = None,
    ) -> Dict[str, Union["Point", "Segment"]]:
        """Drop a perpendicular from a point to a segment.

        Creates the foot point on the segment and a segment from the given
        point to the foot. Both are created as a single undo step.

        Args:
            point_name: Name of the point to project
            segment_name: Name of the target segment
            name: Optional name for the perpendicular segment
            color: Optional color for created drawables

        Returns:
            Dict with keys 'foot' (Point) and 'segment' (Segment)

        Raises:
            ValueError: If point or segment not found, or the point lies on the
                segment's line (the perpendicular would have zero length)
        """
        point = self._get_point(point_name)
        segment = self._get_segment(segment_name)
        self._require_two_places(segment)
        inputs = [point, segment.point1, segment.point2]
        self._require_point_off_line(point, segment, self._compute("perpendicular_foot", inputs, {})[0])
        color = color or default_color
        foot, perpendicular = self._construct_end("perpendicular_foot", inputs, {}, name, color, end_color=color)
        return {"foot": foot, "segment": perpendicular}

    def create_angle_bisector(
        self,
        vertex_name: Optional[str] = None,
        p1_name: Optional[str] = None,
        p2_name: Optional[str] = None,
        *,
        angle_name: Optional[str] = None,
        length: Optional[float] = None,
        name: Optional[str] = None,
        color: Optional[str] = None,
    ) -> "Segment":
        """Create a segment along the bisector of an angle.

        Either provide ``vertex_name``, ``p1_name``, ``p2_name`` directly,
        or ``angle_name`` to look up an existing Angle object.

        Args:
            vertex_name: Name of the vertex point
            p1_name: Name of the first arm endpoint
            p2_name: Name of the second arm endpoint
            angle_name: Name of an existing Angle (alternative to point names)
            length: Total length of the bisector segment (default: 6.0)
            name: Optional name for the created segment
            color: Optional color for the segment

        Returns:
            The created Segment drawable

        Raises:
            ValueError: If inputs not found or angle is degenerate
        """
        params: Dict[str, Any] = {"length": self._resolve_length(length)}
        if angle_name:
            angle = self._get_angle(angle_name)
            inputs: List[Any] = [angle.vertex_point, angle.arm1_point, angle.arm2_point]
            if None in inputs:
                raise ValueError(f"The arms of angle '{angle_name}' have no common end")
            if angle.is_reflex:
                params["reflex"] = True
        elif vertex_name and p1_name and p2_name:
            inputs = [self._get_point(vertex_name), self._get_point(p1_name), self._get_point(p2_name)]
        else:
            raise ValueError("Provide either 'angle_name' or all of 'vertex_name', 'p1_name', 'p2_name'")
        return self._construct_end("angle_bisector", inputs, params, name, color or default_color)[1]

    def _construct_end(
        self,
        op: str,
        inputs: Sequence["Point"],
        params: Dict[str, Any],
        name: Optional[str],
        color: str,
        end_color: Optional[str] = None,
    ) -> Tuple["Point", "Segment"]:
        """A segment from the first input to an end the construction places; both of them."""
        start = inputs[0]
        existing = self.follower.find(op, inputs, params)
        if existing is not None:
            segment = self.segment_manager.get_segment_by_points(start, existing.outputs[0])
            if segment is not None:
                return existing.outputs[0], segment
        place = self._compute(op, inputs, params)[0]

        def build() -> Tuple["Point", "Segment"]:
            if existing is not None:
                end = existing.outputs[0]
            else:
                end = self._new_point(place, self._end_names(name, start)[0], end_color)
                self.follower.add(op, inputs, [end], params)
            return end, self._new_segment(start, end, color)

        foot, segment = self._in_one_step(build)
        return foot, segment

    def create_circumcircle(
        self,
        *,
        triangle_name: Optional[str] = None,
        p1_name: Optional[str] = None,
        p2_name: Optional[str] = None,
        p3_name: Optional[str] = None,
        name: Optional[str] = None,
        color: Optional[str] = None,
    ) -> "Circle":
        """Create the circumscribed circle of a triangle or three points.

        The circumcircle passes through all three vertices.

        Args:
            triangle_name: Name of an existing triangle
            p1_name: Name of the first point (alternative to triangle_name)
            p2_name: Name of the second point
            p3_name: Name of the third point
            name: Optional name for the created circle (see _construct_circle)
            color: Optional color for the circle

        Returns:
            The created Circle drawable

        Raises:
            ValueError: If inputs not found or points are collinear
        """
        if triangle_name:
            corners = self._corners(triangle_name)
        elif p1_name and p2_name and p3_name:
            corners = [self._get_point(p1_name), self._get_point(p2_name), self._get_point(p3_name)]
        else:
            raise ValueError("Provide either 'triangle_name' or all of 'p1_name', 'p2_name', 'p3_name'")
        return self._construct_circle("circumcircle", corners, name, color or default_color)

    def create_incircle(
        self,
        triangle_name: str,
        *,
        name: Optional[str] = None,
        color: Optional[str] = None,
    ) -> "Circle":
        """Create the inscribed circle of a triangle.

        The incircle is tangent to all three sides.

        Args:
            triangle_name: Name of an existing triangle
            name: Optional name for the created circle (see _construct_circle)
            color: Optional color for the circle

        Returns:
            The created Circle drawable

        Raises:
            ValueError: If triangle not found or is degenerate
        """
        return self._construct_circle("incircle", self._corners(triangle_name), name, color or default_color)

    def _construct_circle(self, op: str, corners: Sequence["Point"], name: Optional[str], color: str) -> "Circle":
        """A circle whose centre and radius the construction places.

        Its radius changes, so it is never called after it as D(2.5) would be: without a name of
        its own it is ``circumcircle_ABC``. A name such as D goes to the centre, as in create_circle.
        """
        existing = self.follower.find(op, corners, {}, circle_may_be_gone=True)
        if existing is not None and existing.outputs[1] is not None:
            return existing.outputs[1]
        center_place, (radius,) = self._compute(op, corners, {})
        circle_manager = self.drawable_manager.circle_manager
        circle_name = circle_manager.custom_name_from_request(str(name or "").strip())
        center_name = "" if circle_name else self.name_generator.split_point_names(name, 1)[0]

        def build() -> "Circle":
            center = existing.outputs[0] if existing is not None else self._new_point(center_place, center_name)
            circle = circle_manager.create_circle(
                center.x,
                center.y,
                radius,
                name=circle_name or self._name_after_corners(op, corners),
                color=color,
                extra_graphics=True,
                reuse_existing=False,
                center=center,
            )
            if existing is not None:
                self.follower.remove(existing)
            self.follower.add(op, corners, [center, circle], {})
            return circle

        return self._in_one_step(build)

    @staticmethod
    def _name_after_corners(op: str, corners: Sequence["Point"]) -> str:
        name = f"{op}_{''.join(corner.name for corner in corners)}"
        return name if _PLAIN_NAME.match(name) else op
