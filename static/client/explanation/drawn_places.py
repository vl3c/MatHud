"""Where things are drawn, so that a text about a place goes beside it and not over it.

No browser imports.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, List, Tuple

from drawables.undefined import is_undefined
from view.content_extent import FUNCTION_CLASSES, is_finite, safe_eval

Pixel = Tuple[float, float]

Bounds = Tuple[float, float, float, float]  # left, right, bottom, top

_NEAR = 8.0  # pixels
_ON_LINE = 1e-3  # of the length of a line
_GRID = 24  # steps across the view when looking for a curve that is given by an equation


def is_drawn_at(drawables: Iterable[Any], x: float, y: float, to_screen: Callable[[float, float], Pixel]) -> bool:
    """Whether a point, a line, a circle or the graph of a function passes a place in math coordinates."""
    at = to_screen(x, y)
    return any(
        not is_undefined(drawable) and _distance_to(drawable, x, at, to_screen) <= _NEAR for drawable in drawables
    )


def lines_from(drawables: Iterable[Any], x: float, y: float) -> List[Tuple[float, float]]:
    """The other ends of the segments and vectors that start at a place or pass through it."""
    ends: List[Tuple[float, float]] = []
    for drawable in drawables:
        class_name = drawable.get_class_name()
        if class_name not in ("Segment", "Vector") or is_undefined(drawable):
            continue
        segment = drawable.segment if class_name == "Vector" else drawable
        one, other = ((point.x, point.y) for point in (segment.point1, segment.point2))
        ends += ends_beyond((x, y), one, other)
    return ends


def ends_beyond(place: Pixel, one: Pixel, other: Pixel) -> List[Pixel]:
    """The ends of a line that lie away from a place on it; none when the place is not on it."""
    size = math.dist(one, other)
    if _distance_to_segment(place, one, other) > _ON_LINE * size:
        return []
    return [end for end in (one, other) if math.dist(end, place) > _ON_LINE * size]


def places_of_relation(drawable: Any, bounds: Bounds) -> List[Tuple[float, float]]:
    """Places in the view on the curve of an equation, or in the region of an inequality."""
    left, right, bottom, top = bounds
    xs = [left + (right - left) * step / _GRID for step in range(_GRID + 1)]
    ys = [bottom + (top - bottom) * step / _GRID for step in range(_GRID + 1)]
    if drawable.get_class_name() == "InequalityColoredArea":
        return [(x, y) for x in xs for y in ys if drawable.contains(x, y)]
    rows = [[drawable.value(x, y) for y in ys] for x in xs]
    places = []
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            here = rows[i][j]
            if i < _GRID and here * rows[i + 1][j] < 0:
                places.append((x + (xs[i + 1] - x) * here / (here - rows[i + 1][j]), y))
            if j < _GRID and here * rows[i][j + 1] < 0:
                places.append((x, y + (ys[j + 1] - y) * here / (here - rows[i][j + 1])))
    return places


def _distance_to(drawable: Any, x: float, at: Pixel, to_screen: Callable[[float, float], Pixel]) -> float:
    """In pixels; infinite for what a text may cover, such as an area, and for other kinds of curves."""
    class_name = drawable.get_class_name()
    if class_name == "Point":
        return math.dist(to_screen(drawable.x, drawable.y), at)
    if class_name in ("Segment", "Vector"):
        segment = drawable.segment if class_name == "Vector" else drawable
        ends = (to_screen(point.x, point.y) for point in (segment.point1, segment.point2))
        return _distance_to_segment(at, *ends)
    if class_name == "Circle":
        center = to_screen(drawable.center.x, drawable.center.y)
        edge = to_screen(drawable.center.x + drawable.radius, drawable.center.y)
        return abs(math.dist(center, at) - math.dist(center, edge))
    if class_name in FUNCTION_CLASSES:
        return _distance_to_graph(drawable, x, at, to_screen)
    return math.inf


def _distance_to_segment(at: Pixel, start: Pixel, end: Pixel) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    size = dx * dx + dy * dy
    share = ((at[0] - start[0]) * dx + (at[1] - start[1]) * dy) / size if size > 0 else 0.0
    share = min(1.0, max(0.0, share))
    return math.dist(at, (start[0] + share * dx, start[1] + share * dy))


def _distance_to_graph(function: Any, x: float, at: Pixel, to_screen: Callable[[float, float], Pixel]) -> float:
    """To the graph's tangent at the place, or to the graph straight above and below it where it has none."""
    scale = to_screen(x + 1.0, 0.0)[0] - to_screen(x, 0.0)[0]
    left, right = getattr(function, "left_bound", None), getattr(function, "right_bound", None)
    if (left is not None and x < left) or (right is not None and x > right) or scale <= 0:
        return math.inf
    here = safe_eval(function.function, x)
    if here is None or not is_finite(here):
        return math.inf
    down = abs(to_screen(x, here)[1] - at[1])
    beside = [safe_eval(function.function, x + step / scale) for step in (-1.0, 1.0)]
    if any(value is None or not is_finite(value) for value in beside):
        return down
    slope = (float(beside[1] or 0.0) - float(beside[0] or 0.0)) * scale / 2
    return down / math.hypot(1.0, slope)
