"""Places on the drawing that marks stand on, and what is measured between them.

A place is the name of a point, or its coordinates in plain numbers: "(2, 3)".

No browser imports.
"""

from __future__ import annotations

import math
import re
from typing import Any, NamedTuple, Optional, Sequence

from drawables.undefined import is_undefined

_NUMBER = r"[-−+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_COORDINATES = re.compile(rf"\(?\s*({_NUMBER})\s*[,;]\s*({_NUMBER})\s*\)?$")
_BRACKETED = re.compile(r"^[(\[].*[)\]]$")
# "= 5", "≈ 53.1°", or nothing but a number: a text that gives the measured value itself
_GIVEN_VALUE = re.compile(rf"(?:^|[=≈]\s*)({_NUMBER})\s*(?:°|degrees|deg)?$")

_FULL_PLACES = 2
_EXACT = 1e-9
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


def value_text(value: float) -> str:
    """A measured value with its sign: "= 5" when that is all of it, "≈ 1.41" when it is rounded."""
    shown = _rounded(value)
    is_exact = abs(float(shown) - value) <= _EXACT * max(1.0, abs(value))
    return f"{'=' if is_exact else '≈'} {shown}"


def _rounded(value: float) -> str:
    """At most two decimals, but three digits of a small number, and no zeros at the end."""
    size = abs(value)
    if size >= 1e7 or 0 < size < 1e-3:
        return f"{value:.3g}"
    decimals = _FULL_PLACES
    if 0 < size < 0.1:
        decimals = 2 - math.floor(math.log10(size))
    text = f"{value:.{decimals}f}"
    text = text.rstrip("0").rstrip(".") if "." in text else text
    return "0" if text in ("-0", "") else text


def text_with_value(text: str, value: float, unit: str = "") -> str:
    """What a measured mark shows: its text with the value behind it.

    A text that ends in "?" holds the value back and is shown as it is. A number the text gives itself
    is replaced by the measured one, so "≈ 53°" shows as "≈ 53.13°".

    Raises:
        ValueError: The text gives another value than the measured one
    """
    if text.endswith("?"):
        return text
    shown = f"{value_text(value)}{unit}"
    given = _GIVEN_VALUE.search(text)
    if given is not None:
        if not _is_rounded_value(given.group(1), value):
            raise ValueError(
                f"text says '{text}', but on this drawing it measures {shown[2:]}; leave the number out, it is added"
            )
        text = text[: given.start()]
    text = text.rstrip("=≈ ")
    if not text:
        return shown[2:] if shown.startswith("=") else shown
    return f"{text} {shown}"


def _is_rounded_value(given: str, value: float) -> bool:
    """Whether a number is the value, rounded to as many decimals as it is written with."""
    number = given.replace("−", "-")
    decimals = len(number.split(".")[1]) if "." in number and "e" not in number.lower() else 0
    return abs(float(number) - value) <= 0.5000001 * 10.0**-decimals
