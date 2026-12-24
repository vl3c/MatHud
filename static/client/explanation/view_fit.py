"""Whether a step's view shows what the step is about, and the view that does.

The explanation keeps the view it has as long as it can: it moves or zooms only when something in
focus would be off screen, under the bar or too small to see (``fitted_view``). A closed figure must
be in sight as a whole. A curve without ends never is, so a part of it is enough.

No browser imports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

from drawables.undefined import is_undefined
from view.content_extent import FUNCTION_CLASSES, TRACED_CLASSES, extent_points_of, fenced_values, is_finite, safe_eval

Point = Tuple[float, float]
Box = Tuple[float, float, float, float]  # left, top, right, bottom on the screen
View = Tuple[float, float, float]  # scale factor and offset of a CoordinateMapper

# Pixels kept free around what a new view shows, for names and marks
_MARGIN = 40.0
# ...and on the right, where the names of points are written with their coordinates
_NAME_ROOM = 90.0
# What is in focus is too small to see when all of it lies within this many pixels
_TOO_SMALL = 40.0
_CURVE_SAMPLES = 64
# Of a curve with ends, such as a circle in polar form, this part must be in sight
_TRACED_SHARE = 0.5


@dataclass
class Needs:
    """What a step wants in sight, in math coordinates.

    Attributes:
        points: The corners of what must be in sight as a whole
        curves: Sampled curves of which a part is enough, each with that part's least share
    """

    points: List[Point] = field(default_factory=list)
    curves: List[Tuple[List[Point], float]] = field(default_factory=list)


def needs_of(drawables: Iterable[Any], parts_of: Callable[[Any], List[Any]], x_range: Tuple[float, float]) -> Needs:
    """What the objects in focus need, for a view that shows ``x_range``.

    An object without an extent of its own, such as a shaded area or the plot of a distribution,
    needs what its parts need.
    """
    needs = Needs()
    waiting = list(drawables)
    seen = set()
    while waiting:
        drawable = waiting.pop()
        if id(drawable) in seen or is_undefined(drawable):
            continue
        seen.add(id(drawable))
        class_name = drawable.get_class_name()
        if class_name in FUNCTION_CLASSES:
            needs.curves.append((_function_points(drawable, x_range), 0.0))
        elif class_name == "FunctionsBoundedColoredArea":
            needs.curves.append((_area_points(drawable, x_range), 0.0))
        elif class_name in TRACED_CLASSES:
            needs.curves.append((_finite(extent_points_of(drawable, class_name, _CURVE_SAMPLES)), _TRACED_SHARE))
        elif class_name == "LocusCurve":
            needs.curves.append((_path_points(drawable), _TRACED_SHARE))
        else:
            corners = _finite(extent_points_of(drawable, class_name, _CURVE_SAMPLES))
            corners = corners or _finite(getattr(drawable, "points", None) or [])  # an area given by an expression
            needs.points.extend(corners)
            if not corners:
                waiting.extend(parts_of(drawable))
    needs.curves = [curve for curve in needs.curves if curve[0]]
    return needs


def fitted_view(needs: Needs, mapper: Any, bottom_inset: float = 0.0) -> Optional[View]:
    """The view to change to, or None when the present one shows what is needed.

    What fits is only brought into sight, at the present zoom; the zoom changes for what is too
    large or too small.
    """
    width, height = float(mapper.canvas_width), float(mapper.canvas_height) - bottom_inset
    if width <= _MARGIN + _NAME_ROOM or height <= 2 * _MARGIN:
        return None
    sight: Box = (0.0, 0.0, width, height)
    wanted = list(needs.points)
    is_all_shown = all(_is_inside(point, mapper, sight) for point in needs.points)
    in_sight: List[Point] = []  # of the curves that are shown already, to keep it there
    for points, share in needs.curves:
        inside = [point for point in points if _is_inside(point, mapper, sight)]
        if inside and len(inside) >= share * len(points):
            in_sight += inside
        else:
            wanted += points
            is_all_shown = False
    if not wanted or (is_all_shown and not _is_too_small(wanted + in_sight, mapper)):
        return None
    room: Box = (_MARGIN, _MARGIN, width - _NAME_ROOM, height - _MARGIN)
    return _view_of(wanted + in_sight, mapper, room)


def _view_of(points: Sequence[Point], mapper: Any, room: Box) -> View:
    """The view with the points inside the room."""
    left, right = min(x for x, _ in points), max(x for x, _ in points)
    bottom, top = min(y for _, y in points), max(y for _, y in points)
    room_width, room_height = room[2] - room[0], room[3] - room[1]
    scale = float(mapper.scale_factor)
    fits = (right - left) * scale <= room_width and (top - bottom) * scale <= room_height
    if fits and not _is_too_small(points, mapper):
        x0, y0 = mapper.math_to_screen(left, top)
        x1, y1 = mapper.math_to_screen(right, bottom)
        dx = max(room[0] - x0, 0.0) + min(room[2] - x1, 0.0)
        dy = max(room[1] - y0, 0.0) + min(room[3] - y1, 0.0)
        return scale, float(mapper.offset.x) + dx, float(mapper.offset.y) + dy
    scale = min(room_width / max(right - left, 1e-12), room_height / max(top - bottom, 1e-12))
    offset_x = (room[0] + room[2]) / 2 - float(mapper.origin.x) - (left + right) / 2 * scale
    offset_y = (room[1] + room[3]) / 2 - float(mapper.origin.y) + (bottom + top) / 2 * scale
    return scale, offset_x, offset_y


def _is_inside(point: Point, mapper: Any, box: Box) -> bool:
    x, y = mapper.math_to_screen(point[0], point[1])
    # Half a pixel, so that a figure the view was fitted to counts as inside
    return bool(box[0] - 0.5 <= x <= box[2] + 0.5 and box[1] - 0.5 <= y <= box[3] + 0.5)


def _is_too_small(points: Sequence[Point], mapper: Any) -> bool:
    """Whether all of it is one speck on the screen; a single point has no size to look at."""
    xs, ys = [x for x, _ in points], [y for _, y in points]
    size = max(max(xs) - min(xs), max(ys) - min(ys))
    return 0 < size and size * float(mapper.scale_factor) < _TOO_SMALL


def _finite(points: Iterable[Point]) -> List[Point]:
    return [(x, y) for x, y in points if is_finite(x) and is_finite(y)]


def _function_points(function: Any, x_range: Tuple[float, float]) -> List[Point]:
    """Samples over what the view shows of the function, or over its own range if that is elsewhere."""
    left, right = _overlap(function.left_bound, function.right_bound, x_range)
    return _fenced([(x, safe_eval(function.function, x)) for x in _even(left, right)])


def _area_points(area: Any, x_range: Tuple[float, float]) -> List[Point]:
    """Samples of both edges of the area between two functions."""
    first, last = area._get_bounds()
    left, right = _overlap(first, last, x_range)
    points: List[Point] = []
    for edge in (area.func1, area.func2):
        points += _fenced([(x, _height(edge, x)) for x in _even(left, right)])
    return points


def _height(edge: Any, x: float) -> Optional[float]:
    """An edge of an area is a function, a number, or None for the x-axis."""
    if edge is None:
        return 0.0
    return float(edge) if isinstance(edge, (int, float)) else safe_eval(edge.function, x)


def _path_points(locus: Any) -> List[Point]:
    path = locus.path
    if path is None:
        return []
    points = _finite([(float(place[0]), float(place[1])) for run in path.runs for place in run])
    return points[:: max(1, len(points) // _CURVE_SAMPLES)]


def _overlap(left: Optional[float], right: Optional[float], x_range: Tuple[float, float]) -> Tuple[float, float]:
    """The part of [left, right] in the range; the whole of it when they do not meet."""
    low = x_range[0] if left is None or not math.isfinite(left) else max(float(left), x_range[0])
    high = x_range[1] if right is None or not math.isfinite(right) else min(float(right), x_range[1])
    if low < high:
        return low, high
    width = x_range[1] - x_range[0]
    if left is None or not math.isfinite(left):
        return float(right or 0.0) - width, float(right or 0.0)
    if right is None or not math.isfinite(right):
        return float(left), float(left) + width
    return float(left), float(right)


def _even(left: float, right: float) -> List[float]:
    return [left + (right - left) * index / _CURVE_SAMPLES for index in range(_CURVE_SAMPLES + 1)]


def _fenced(samples: Iterable[Tuple[float, Optional[float]]]) -> List[Point]:
    """The samples with a value, without the spikes beside an asymptote."""
    points = [(x, y) for x, y in samples if y is not None and is_finite(y)]
    kept = fenced_values([y for _, y in points])
    if not kept:
        return []
    low, high = kept[0], kept[-1]
    return [(x, y) for x, y in points if low <= y <= high]
