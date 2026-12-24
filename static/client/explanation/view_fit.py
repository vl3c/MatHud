"""Whether a step's view shows what the step is about, and the view that does.

The explanation keeps the view it has as long as it can: it moves or zooms only when something in
focus would be off screen, under the bar or too small to see (``fitted_view``). A closed figure must
be in sight as a whole. A curve without ends never is, so a part of it is enough.

No browser imports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

from drawables.undefined import is_undefined
from view.content_extent import FUNCTION_CLASSES, TRACED_CLASSES, extent_points_of, fenced_values, is_finite, safe_eval

Point = Tuple[float, float]
Box = Tuple[float, float, float, float]  # left, top, right, bottom on the screen
View = Tuple[float, float, float]  # scale factor and offset of a CoordinateMapper
Bounds = Tuple[float, float, float, float]  # left, right, bottom, top of a view, in math coordinates
Height = Callable[[float], Optional[float]]
Samples = List[Tuple[float, Optional[float]]]

# Pixels kept free around what a new view shows, for names and marks
_MARGIN = 40.0
# ...and on the right, where the names of points are written with their coordinates
_NAME_ROOM = 90.0
# What is in focus is too small to see when all of it lies within this many pixels
_TOO_SMALL = 40.0
# ...and is enlarged to this share of the view, so that what is around it stays in sight
_SMALL_SHARE = 0.3
# ...unless rounding is all that lies between two places: this share of the view or of the coordinates
_SAME_PLACE = 1e-9
_CURVE_SAMPLES = 64
# To find a steep graph, or one that begins far away
_FINE_SAMPLES = 800
_HALVINGS = 40
_FARTHER_OUT = (10.0, 100.0)
# How much smaller the drawing may get to show a curve as a whole; of a larger one, a part is shown
_MOST_ZOOM_OUT = 20.0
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


def needs_of(drawables: Iterable[Any], parts_of: Callable[[Any], List[Any]], bounds: Bounds) -> Needs:
    """What the objects in focus need, for a view that shows ``bounds``.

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
            needs.curves.append((_function_points(drawable, bounds), 0.0))
        elif class_name == "FunctionsBoundedColoredArea":
            needs.curves.append((_area_points(drawable, bounds), 0.0))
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
    room: Box = (_MARGIN, _MARGIN, width - _NAME_ROOM, height - _MARGIN)
    wanted = list(needs.points)
    is_all_shown = all(_is_inside(point, mapper, sight) for point in needs.points)
    nearest: List[Point] = []  # on the curves that are too large to show as a whole
    is_cut_off = False  # whether a curve goes on outside; then it is not small
    for points, share in needs.curves:
        inside = [point for point in points if _is_inside(point, mapper, sight)]
        if inside and (len(inside) >= share * len(points) or not _is_whole_possible(points, mapper, room)):
            wanted += inside  # shown already, and stays so
            is_cut_off = is_cut_off or len(inside) < len(points)
        else:
            is_all_shown = False
            if _is_whole_possible(points, mapper, room):
                wanted += points
            else:
                nearest.append(_nearest(points, mapper, room))
    if nearest and not wanted:
        middle = ((room[0] + room[2]) / 2, (room[1] + room[3]) / 2)
        return _view_of(nearest, mapper, middle + middle)  # the curve goes on around it
    wanted += nearest
    if not wanted or (is_all_shown and (is_cut_off or not _is_too_small(wanted, mapper))):
        return None
    return _view_of(wanted, mapper, room)


def _is_whole_possible(points: Sequence[Point], mapper: Any, room: Box) -> bool:
    """Whether a curve can be shown as a whole without zooming out so far that all else is a speck."""
    return _fitting_scale(points, room) * _MOST_ZOOM_OUT >= float(mapper.scale_factor)


def _nearest(points: Sequence[Point], mapper: Any, room: Box) -> Point:
    """The place on a curve that is nearest to the middle of the view."""
    x0, y0 = (room[0] + room[2]) / 2, (room[1] + room[3]) / 2

    def distance(point: Point) -> float:
        x, y = mapper.math_to_screen(point[0], point[1])
        return math.hypot(x - x0, y - y0)

    return min(points, key=distance)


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
    is_small = _is_too_small(points, mapper)
    scale = _fitting_scale(points, room) * (_SMALL_SHARE if is_small else 1.0)
    offset_x = (room[0] + room[2]) / 2 - float(mapper.origin.x) - (left + right) / 2 * scale
    offset_y = (room[1] + room[3]) / 2 - float(mapper.origin.y) + (bottom + top) / 2 * scale
    return scale, offset_x, offset_y


def _fitting_scale(points: Sequence[Point], room: Box) -> float:
    """The scale at which the points just fill the room."""
    xs, ys = [x for x, _ in points], [y for _, y in points]
    across, up = max(xs) - min(xs), max(ys) - min(ys)
    return min((room[2] - room[0]) / max(across, 1e-300), (room[3] - room[1]) / max(up, 1e-300))


def _is_inside(point: Point, mapper: Any, box: Box) -> bool:
    x, y = mapper.math_to_screen(point[0], point[1])
    # Half a pixel, so that a figure the view was fitted to counts as inside
    return bool(box[0] - 0.5 <= x <= box[2] + 0.5 and box[1] - 0.5 <= y <= box[3] + 0.5)


def _is_too_small(points: Sequence[Point], mapper: Any) -> bool:
    """Whether all of it is one speck on the screen.

    A single place has no size to look at, and neither have two that only rounding keeps apart.
    """
    xs, ys = [x for x, _ in points], [y for _, y in points]
    size = max(max(xs) - min(xs), max(ys) - min(ys))
    scale = float(mapper.scale_factor)
    largest = max(max(abs(x) for x in xs), max(abs(y) for y in ys), float(mapper.canvas_width) / scale)
    return size > _SAME_PLACE * largest and size * scale < _TOO_SMALL


def _finite(points: Iterable[Point]) -> List[Point]:
    return [(x, y) for x, y in points if is_finite(x) and is_finite(y)]


def _function_points(function: Any, bounds: Bounds) -> List[Point]:
    """Samples of a function; see ``_curve_points``."""
    return _curve_points(lambda x: safe_eval(function.function, x), function.left_bound, function.right_bound, bounds)


def _area_points(area: Any, bounds: Bounds) -> List[Point]:
    """Samples of both edges of the area between two functions."""
    left, right = area._get_bounds()
    points: List[Point] = []
    for edge in (area.func1, area.func2):
        points += _curve_points(partial(_height, edge), left, right, bounds)
    return points


def _curve_points(height: Height, left: Optional[float], right: Optional[float], bounds: Bounds) -> List[Point]:
    """Samples over what the view shows of a graph, or over its own range if that is elsewhere.

    A steep graph can cross the view between two samples, so it is looked at more closely before it
    counts as out of sight. One without a value in the view is looked for farther out.
    """
    x_range, y_range = bounds[:2], bounds[2:]
    first, last = _overlap(left, right, x_range)
    points = _fenced(_sampled(height, first, last, _CURVE_SAMPLES))
    if any(y_range[0] <= y <= y_range[1] for _, y in points):
        return points
    points += _places_in_sight(_sampled(height, first, last, _FINE_SAMPLES), height, y_range)
    for factor in _FARTHER_OUT:
        if points:
            break
        middle, reach = (x_range[0] + x_range[1]) / 2, (x_range[1] - x_range[0]) / 2 * factor
        first, last = _overlap(left, right, (middle - reach, middle + reach))
        points = _fenced(_sampled(height, first, last, _FINE_SAMPLES))
    return points


def _places_in_sight(samples: Samples, height: Height, y_range: Tuple[float, float]) -> List[Point]:
    """The samples between two heights, and a place between each two samples that lie on either side of them."""
    low, high = y_range
    found = [(x, y) for x, y in samples if y is not None and low <= y <= high]
    for (x0, y0), (x1, y1) in zip(samples, samples[1:]):
        if y0 is None or y1 is None or not (min(y0, y1) < low and max(y0, y1) > high):
            continue
        for _ in range(_HALVINGS):
            x = (x0 + x1) / 2
            y = height(x)
            if y is None:
                break
            if low <= y <= high:
                found.append((x, y))
                break
            if (y < low) == (y0 < low):
                x0 = x
            else:
                x1 = x
    return found


def _sampled(height: Height, left: float, right: float, count: int) -> Samples:
    """Even samples; of a graph that has values on a small part only, such as a semicircle, over that part."""
    samples = _evenly(height, left, right, count)
    valued = [index for index, (_, y) in enumerate(samples) if y is not None]
    if not valued or len(valued) > count / 4:
        return samples
    return _evenly(height, samples[max(valued[0] - 1, 0)][0], samples[min(valued[-1] + 1, count)][0], count)


def _evenly(height: Height, left: float, right: float, count: int) -> Samples:
    places = [left + (right - left) * index / count for index in range(count + 1)]
    return [(x, height(x)) for x in places]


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


def _fenced(samples: Samples) -> List[Point]:
    """The samples with a value, without the spikes beside an asymptote."""
    points = [(x, y) for x, y in samples if y is not None and is_finite(y)]
    kept = fenced_values([y for _, y in points])
    if not kept:
        return []
    low, high = kept[0], kept[-1]
    return [(x, y) for x, y in points if low <= y <= high]
