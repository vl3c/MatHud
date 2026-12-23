"""What a sampled path looks like: a line, a circle or neither, in words for the model.

No browser imports.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence, Tuple

Vec = Tuple[float, float]
Run = Tuple[Vec, ...]

# Tolerance, for the path's size, of a path that is a line or a circle
SAME_SHAPE = 1e-6
_ROUNDING = 1e-11
# An arc with a radius so many times its length may as well be of a parabola
_FLATTEST_ARC = 20.0
_LARGEST_LINE = 1e9
_LINE_PARTS = 8


def extent(places: Sequence[Vec]) -> Tuple[Vec, Vec]:
    xs, ys = [x for x, _ in places], [y for _, y in places]
    return (min(xs), max(xs)), (min(ys), max(ys))


def distance(first: Vec, second: Vec) -> float:
    return math.hypot(first[0] - second[0], first[1] - second[1])


def describe_shape(runs: Sequence[Run]) -> str:
    """The line or the circle all runs are on; "" for any other path."""
    places = [place for run in runs for place in run]
    if len(places) < 2:
        return ""
    first = max(places, key=lambda place: distance(place, places[0]))
    second = max(places, key=lambda place: distance(place, first))
    size = distance(first, second)
    dx, dy = (second[0] - first[0]) / size, (second[1] - first[1]) / size

    def beside(place: Vec) -> float:
        return dx * (place[1] - first[1]) - dy * (place[0] - first[0])

    third = max(places, key=lambda place: abs(beside(place)))
    if abs(beside(third)) <= SAME_SHAPE * size:
        is_line = size < _LARGEST_LINE and all(_is_flat(run, beside, size) for run in runs)
        return f"the line {_line_text(first, dx, dy, size)}" if is_line else ""
    center = _circle_center(first, second, third)
    radius = distance(center, first)
    if radius > _FLATTEST_ARC * size or any(
        abs(distance(center, place) - radius) > SAME_SHAPE * size for place in places
    ):
        return ""
    x, y = (_number(value, radius) for value in center)
    return f"the circle with centre ({x}, {y}) and radius {radius:.6g}"


def _is_flat(run: Run, beside: Callable[[Vec], float], size: float) -> bool:
    """Whether every part of the run keeps to the line for its own size: 10^x looks like x = 0 as a whole."""
    length = max(2, math.ceil(len(run) / _LINE_PARTS))
    for index in range(0, len(run), length):
        part = run[index : index + length]
        (left, right), (bottom, top) = extent(part)
        allowed = SAME_SHAPE * max(right - left, top - bottom) + _ROUNDING * size
        if any(abs(beside(place)) > allowed for place in part):
            return False
    return True


def _line_text(place: Vec, dx: float, dy: float, size: float) -> str:
    """y = 2x + 1, or x = 3."""
    if abs(dx) <= SAME_SHAPE:
        return f"x = {_number(place[0], size)}"
    slope = dy / dx
    if abs(slope) <= SAME_SHAPE:
        return f"y = {_number(place[1], size)}"
    height = _number(place[1] - slope * place[0], size)
    shown = f"{slope:.6g}"
    term = {"1": "x", "-1": "-x"}.get(shown, f"{shown}x")
    if height == "0":
        return f"y = {term}"
    return f"y = {term} {'-' if height[0] == '-' else '+'} {height.lstrip('-')}"


def _circle_center(first: Vec, second: Vec, third: Vec) -> Vec:
    """The centre of the circle through three places that are on no line."""
    bx, by, cx, cy = second[0] - first[0], second[1] - first[1], third[0] - first[0], third[1] - first[1]
    twice_area = 2 * (bx * cy - by * cx)
    b_squared, c_squared = bx * bx + by * by, cx * cx + cy * cy
    x = (cy * b_squared - by * c_squared) / twice_area
    y = (bx * c_squared - cx * b_squared) / twice_area
    return first[0] + x, first[1] + y


def _number(value: float, size: float) -> str:
    """The number with 6 digits; 0 where it is only a rounding error of a figure of that size."""
    return "0" if abs(value) <= SAME_SHAPE * size else f"{value:.6g}"
