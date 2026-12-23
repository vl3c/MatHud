"""Which existing points a tool call means by the coordinates and the name it gives.

The model reads coordinates rounded to six significant digits from the canvas text, and two
points can lie on the same spot (the midpoint of a base and the foot of a height). So a pair of
coordinates is matched against, in this order:

1. a point that the requested name spells ("CH" spells C and H) and that is at the coordinates,
2. any point at the coordinates,
3. a point that the requested name spells and that is close to the coordinates,
4. a point whose coordinates, as the canvas text prints them, are exactly the given ones.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any, Iterable, List, NamedTuple, Optional, Sequence, Tuple

from utils.geometry.points import EPSILON, point_matches_coordinates

if TYPE_CHECKING:
    from drawables.point import Point

# How far a point named in the call may be from the given coordinates, as a part of the figure's
# smallest side: enough for coordinates rounded to two or three decimals.
NAMED_POINT_REACH = 0.005

# The canvas text gives the model this many significant digits (server/canvas_state_formatter.py).
PRINTED_DIGITS = 6

_POINT_NAME = re.compile(r"[A-Z]'*")


class FoundPoint(NamedTuple):
    """The point found for a pair of coordinates (None when there is none)."""

    point: Optional["Point"]
    # The requested name spells this point, so no other point on the same spot will do.
    named: bool

    def matches(self, point: Any, x: float, y: float) -> bool:
        """Whether a figure standing on ``point`` stands where the call asks for, at (x, y)."""
        if point is self.point:
            return True
        return not self.named and point_matches_coordinates(point, x, y)

    def is_center_of(self, figure: Any, x: float, y: float) -> bool:
        return self.matches(figure.center, x, y)


def names_spelled_in(text: Optional[str]) -> List[str]:
    """The point names in a requested name: C and H in "CH", A, B and C in "angle_ABC"."""
    if not text:
        return []
    return _POINT_NAME.findall(text) or _POINT_NAME.findall(text.upper())


def find_points(
    points: Iterable[Any],
    coordinates: Sequence[Tuple[float, float]],
    requested_name: Optional[str] = "",
    size: float = 0.0,
) -> List[FoundPoint]:
    """The existing point for each pair of coordinates; no point is found for two of them.

    Args:
        points: The points on the canvas.
        coordinates: Where the figure's points are to be.
        requested_name: The name asked for, which can spell the points.
        size: The figure's smallest side, or its radius.
    """
    candidates = list(points)
    names = names_spelled_in(requested_name)
    found: List[FoundPoint] = []
    for x, y in coordinates:
        match = _find_point(candidates, float(x), float(y), names, size * NAMED_POINT_REACH)
        if match.point is not None:
            candidates = [point for point in candidates if point is not match.point]
        found.append(match)
    return found


def _find_point(candidates: List[Any], x: float, y: float, names: List[str], reach: float) -> FoundPoint:
    here = [point for point in candidates if point_matches_coordinates(point, x, y)]
    named = [point for point in candidates if point.name in names]
    for point in named:
        if any(point is other for other in here) or is_printed_at(point, x, y):
            return FoundPoint(point, True)
    if here:
        return FoundPoint(here[0], False)
    nearest = _nearest([point for point in named if _distance(point, x, y) <= reach], x, y)
    if nearest is not None:
        return FoundPoint(nearest, True)
    return FoundPoint(_nearest([point for point in candidates if is_printed_at(point, x, y)], x, y), False)


def points_at(points: Iterable[Any], x: float, y: float) -> List[Any]:
    """Every point at the coordinates, or else every point whose printed coordinates they are."""
    candidates = list(points)
    here = [point for point in candidates if point_matches_coordinates(point, x, y)]
    return here or [point for point in candidates if is_printed_at(point, x, y)]


def is_printed_at(point: Any, x: float, y: float) -> bool:
    """Whether the canvas text shows the point at exactly these coordinates."""
    return _is_printed_as(point.x, x) and _is_printed_as(point.y, y)


def _is_printed_as(value: float, given: float) -> bool:
    difference = abs(value - given)
    if difference < EPSILON:
        return True
    if difference > abs(value) * 1e-5:  # rounding to six digits changes less; formatting is slow
        return False
    return float(f"{float(value):.{PRINTED_DIGITS}g}") == float(given)


def smallest_side(coordinates: Sequence[Tuple[float, float]]) -> float:
    """The shortest distance between two of the coordinates that differ; 0 when none do."""
    distances = [
        math.hypot(x2 - x1, y2 - y1)
        for index, (x1, y1) in enumerate(coordinates)
        for x2, y2 in coordinates[index + 1 :]
    ]
    return min((distance for distance in distances if distance > EPSILON), default=0.0)


def _nearest(points: List[Any], x: float, y: float) -> Optional[Any]:
    return min(points, key=lambda point: _distance(point, x, y), default=None)


def _distance(point: Any, x: float, y: float) -> float:
    return math.hypot(point.x - x, point.y - y)
