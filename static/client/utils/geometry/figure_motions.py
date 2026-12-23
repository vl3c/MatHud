"""How two objects moved together: the motion that takes a whole figure from one place to another.

The intersections of two objects move with them when both are moved, turned, reflected or enlarged
alike. So after a figure was moved as a whole, however far, it is certain which intersection is
which (IntersectionTracker). A ``Pose`` is what tells where an object is; ``motion_between``
finds the one motion that fits the poses of both objects.

Points are complex numbers here: every such motion is z -> a z + b, or a conj(z) + b with a reflection.

No browser imports.
"""

from __future__ import annotations

import cmath
import math
from typing import Any, List, Optional, Sequence, Tuple

from expressions.compiled_expression import parameter_values
from utils.geometry.intersections.drawn_shapes import POLYGON_CLASSES
from utils.geometry.intersections.tolerances import Point2

# How far a point may be from where the motion takes it, for the size of the figure
_TOLERANCE = 1e-7
# The ends of a graph's stretch of x, to notice another stretch
_ENDS_DECIMALS = 9


class Pose:
    """Where an object is.

    Attributes:
        points: Its points, in an order that stays the same
        lengths: Its radii
        axis: The end of an ellipse's first axis, which may as well be the other end
        only_shifts: Whether the object can only be shifted, as a graph can; then ``points`` holds
            how far it was, all in all
        shape: What tells a graph from another one that is no shifted copy of it: its definition
            before it was shifted, its parameters and its ends
    """

    def __init__(
        self,
        points: Sequence[complex],
        lengths: Sequence[float] = (),
        axis: Optional[complex] = None,
        only_shifts: bool = False,
        shape: str = "",
    ) -> None:
        self.points = list(points)
        self.lengths = list(lengths)
        self.axis = axis
        self.only_shifts = only_shifts
        self.shape = shape


class Motion:
    """z -> turn z + shift, or turn conj(z) + shift."""

    def __init__(self, turn: complex, shift: complex, reflects: bool = False) -> None:
        self.turn = turn
        self.shift = shift
        self.reflects = reflects

    def is_none(self) -> bool:
        return self.turn == 1 and self.shift == 0 and not self.reflects

    def of(self, z: complex) -> complex:
        return self.turn * (z.conjugate() if self.reflects else z) + self.shift

    def moved(self, x: float, y: float) -> Point2:
        z = self.of(complex(x, y))
        return z.real, z.imag


def pose_of(value: Any) -> Pose:
    """The pose of an object as a construction takes it: a pair of points, or a drawable."""
    if isinstance(value, tuple):
        return Pose([complex(x, y) for x, y in value])
    class_name = value.get_class_name()
    if class_name in POLYGON_CLASSES:
        return Pose([complex(point.x, point.y) for point in value.get_vertices()])
    if class_name == "Circle":
        return Pose([complex(value.center.x, value.center.y)], [float(value.radius)])
    if class_name == "CircleArc":
        ends = [complex(value.center_x, value.center_y), *(complex(p.x, p.y) for p in (value.point1, value.point2))]
        return Pose(ends)
    if class_name == "Ellipse":
        center = complex(value.center.x, value.center.y)
        axis = center + cmath.rect(value.radius_x, math.radians(value.rotation_angle))
        return Pose([center], [float(value.radius_x), float(value.radius_y)], axis)
    return _graph_pose(value)


def _graph_pose(graph: Any) -> Pose:
    x, y = graph.translated_by
    values = parameter_values()
    parameters = [(name, values.get(name)) for name in graph.parameter_names()]
    ends = [
        None if end is None else round(end - x, _ENDS_DECIMALS)
        for end in (getattr(graph, "left_bound", None), getattr(graph, "right_bound", None))
    ]
    return Pose([complex(x, y)], only_shifts=True, shape=repr([graph.drawn_as, parameters, ends]))


def motion_between(before: Sequence[Pose], after: Sequence[Pose]) -> Optional[Motion]:
    """The motion that took both objects from the first poses to the second; None if there is none.

    Of several, for a symmetric figure, it is the one that turns least, and no reflection.
    """
    if [_kind(pose) for pose in before] != [_kind(pose) for pose in after]:
        return None
    fitting = [motion for motion in _candidates(before, after) if _fits(motion, before, after)]
    return min(fitting, key=lambda motion: (motion.reflects, abs(motion.turn - 1)), default=None)


def _kind(pose: Pose) -> Tuple[int, int, bool, str]:
    return len(pose.points), len(pose.lengths), pose.axis is None, pose.shape


def _candidates(before: Sequence[Pose], after: Sequence[Pose]) -> List[Motion]:
    old, new = ([point for pose in poses for point in pose.points] for poses in (before, after))
    shifted = Motion(1, new[0] - old[0])
    if any(pose.only_shifts for pose in before):
        return [shifted]
    found = [shifted]
    far = max(range(len(old)), key=lambda index: abs(old[index] - old[0]))
    seconds = [(old[far], new[far])]
    for index, (pose, pose_after) in enumerate(zip(before, after)):
        if pose.axis is not None and pose_after.axis is not None:
            seconds.append((pose.axis, pose_after.axis))
            seconds.append((pose.axis, 2 * after[index].points[0] - pose_after.axis))
    for second, second_after in seconds:
        way, way_after = second - old[0], second_after - new[0]
        if way and way_after:
            turn, mirrored = way_after / way, way_after / way.conjugate()
            found.append(Motion(turn, new[0] - turn * old[0]))
            found.append(Motion(mirrored, new[0] - mirrored * old[0].conjugate(), reflects=True))
    return found


def _fits(motion: Motion, before: Sequence[Pose], after: Sequence[Pose]) -> bool:
    size = max(1.0, *(abs(point) for pose in after for point in pose.points))
    slack = _TOLERANCE * size
    for pose, pose_after in zip(before, after):
        if any(abs(motion.of(a) - b) > slack for a, b in zip(pose.points, pose_after.points)):
            return False
        if any(abs(abs(motion.turn) * a - b) > slack for a, b in zip(pose.lengths, pose_after.lengths)):
            return False
        if pose.axis is not None and pose_after.axis is not None:
            end, other_end = pose_after.axis, 2 * pose_after.points[0] - pose_after.axis
            if min(abs(motion.of(pose.axis) - end), abs(motion.of(pose.axis) - other_end)) > slack:
                return False
    return True
