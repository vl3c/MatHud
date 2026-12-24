"""Which existing points a tool call means by the coordinates and the name it gives.

The model reads coordinates rounded to six significant digits from the canvas text, and two
points can lie on the same spot (the midpoint of a base and the foot of a height). So a pair of
coordinates is matched against, in this order:

1. a point that the requested name spells ("CH" spells C and H) and that is at the coordinates,
2. any point at the coordinates,
3. a point that the requested name spells and whose coordinates, rounded, are the given ones
   (0.33 for 1/3),
4. a point whose coordinates, as the canvas text prints them, are exactly the given ones.

A point that is hidden, because it is undefined now, is never meant by coordinates.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any, Iterable, List, NamedTuple, Optional, Sequence, Tuple

from drawables.undefined import is_undefined
from utils.geometry.points import EPSILON, point_matches_coordinates

if TYPE_CHECKING:
    from drawables.point import Point

# The most a coordinate of a point named in the call may change by rounding, as a part of it.
MOST_ROUNDING = 0.02

# The most a coordinate given as 0 may really be, as a part of the point's distance from the origin.
MOST_ROUNDING_TO_ZERO = 2e-5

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
    points: Iterable[Any], coordinates: Sequence[Tuple[float, float]], requested_name: Optional[str] = ""
) -> List[FoundPoint]:
    """The existing point for each pair of coordinates.

    Different coordinates never share a point, and the same coordinates given twice always do, so
    the caller sees a side without length as one.

    Args:
        points: The points on the canvas.
        coordinates: Where the figure's points are to be.
        requested_name: The name asked for, which can spell the points.
    """
    candidates = [point for point in points if not is_undefined(point)]
    names = names_spelled_in(requested_name)
    found: List[FoundPoint] = []
    for index, (x, y) in enumerate(coordinates):
        earlier = _index_of(coordinates[:index], x, y)
        match = _find_point(candidates, float(x), float(y), names) if earlier is None else found[earlier]
        candidates = [point for point in candidates if point is not match.point]
        found.append(match)
    return found


def _index_of(coordinates: Sequence[Tuple[float, float]], x: float, y: float) -> Optional[int]:
    for index, (other_x, other_y) in enumerate(coordinates):
        if abs(other_x - x) < EPSILON and abs(other_y - y) < EPSILON:
            return index
    return None


def _find_point(candidates: List[Any], x: float, y: float, names: List[str]) -> FoundPoint:
    here = [point for point in candidates if point_matches_coordinates(point, x, y)]
    named = [point for point in candidates if point.name in names]
    for point in named:
        if any(point is other for other in here) or is_printed_at(point, x, y):
            return FoundPoint(point, True)
    if here:
        return FoundPoint(here[0], False)
    for point in named:
        if _is_nearly_at(point, x, y):
            return FoundPoint(point, True)
    return FoundPoint(_nearest([point for point in candidates if is_printed_at(point, x, y)], x, y), False)


def _is_nearly_at(point: Any, x: float, y: float) -> bool:
    """Whether the coordinates are the point's, rounded. A 0 may stand for what is tiny beside its other
    coordinate: a point at angle 3.1416 of a circle is not quite on the axis."""
    tiny = MOST_ROUNDING_TO_ZERO * math.hypot(point.x, point.y)
    return all(
        is_rounded_to(value, given) or (given == 0 and abs(value) <= tiny)
        for value, given in ((point.x, x), (point.y, y))
    )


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
    nearest = round(value)
    if abs(value - nearest) <= EPSILON * max(1.0, abs(value)):  # whole numbers are printed in full
        return bool(nearest == given)
    return float(f"{float(value):.{PRINTED_DIGITS}g}") == float(given)


def is_rounded_to(value: float, given: float) -> bool:
    """Whether ``given`` is the coordinate rounded to two decimals or more: 0.33 for 1/3, but not 0.3.

    A number with fewer decimals must be very close: 2 for 1.99999, but not for 1.999.
    """
    if _is_printed_as(value, given):
        return True
    if abs(value - given) > MOST_ROUNDING * abs(value):
        return False
    fewest_decimals = 4 if abs(round(given, 1) - given) < EPSILON else 2
    return any(abs(round(value, decimals) - given) < EPSILON for decimals in range(fewest_decimals, PRINTED_DIGITS))


def _nearest(points: List[Any], x: float, y: float) -> Optional[Any]:
    return min(points, key=lambda point: _distance(point, x, y), default=None)


def _distance(point: Any, x: float, y: float) -> float:
    return math.hypot(point.x - x, point.y - y)
