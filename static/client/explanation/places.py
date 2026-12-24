"""Places on the drawing that marks stand on, and the distances and angles between them.

A place is the name of a point, or its coordinates in plain numbers: "(2, 3)".

No browser imports.
"""

from __future__ import annotations

import math
import re
from typing import Any, NamedTuple, Optional, Sequence

from drawables.undefined import is_undefined

_NUMBER = r"[-−+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_COORDINATES = re.compile(rf"[(\[]?\s*({_NUMBER})\s*[,;]\s*({_NUMBER})\s*[)\]]?$")
_BRACKETED = re.compile(r"^[(\[].*[)\]]$")

# How far from 90 degrees still gets a square corner; more shows as another number
_RIGHT_ANGLE = 0.005


class Place(NamedTuple):
    """A place in math coordinates, and the point that stands there when it was given by its name."""

    x: float
    y: float
    point: Optional[Any] = None


def read_place(text: str, drawables: Sequence[Any]) -> Place:
    """The place a mark names.

    Raises:
        ValueError: It is neither a point on the drawing nor a pair of numbers
    """
    coordinates = _COORDINATES.match(text)
    if coordinates is not None:
        x, y = (float(number.replace("−", "-")) for number in coordinates.groups())
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"'{text}' is too far away")
        return Place(x, y)
    if _BRACKETED.match(text):
        raise ValueError(f"'{text}' is not a pair of plain numbers such as (2, 3.5)")
    found = [drawable for drawable in drawables if drawable.name == text]
    points = [drawable for drawable in found if drawable.get_class_name() == "Point"]
    if not points:
        kind = f"is a {found[0].get_class_name().lower()}, not a point" if found else "is not a point on the canvas"
        raise ValueError(f"'{text}' {kind}; a place is the name of a point, or coordinates such as (2, 3)")
    if is_undefined(points[0]):
        raise ValueError(f"point {text} has no place at the moment")
    return Place(float(points[0].x), float(points[0].y), points[0])


def is_coordinates(text: str) -> bool:
    return _COORDINATES.match(text) is not None


def distance(start: Place, end: Place) -> float:
    return math.hypot(end.x - start.x, end.y - start.y)


def angle_degrees(first: Place, corner: Place, last: Place) -> float:
    """The angle at the corner, from 0 to 180 degrees."""
    ax, ay = first.x - corner.x, first.y - corner.y
    bx, by = last.x - corner.x, last.y - corner.y
    return math.degrees(math.atan2(abs(ax * by - ay * bx), ax * bx + ay * by))


def is_right_angle(degrees: float) -> bool:
    return abs(degrees - 90.0) < _RIGHT_ANGLE
