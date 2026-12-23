"""Which intersection of two objects a placed point is, found again after the objects changed.

Two objects can meet several times, so the point remembers which meeting it is:

- a line with a line, circle, arc or ellipse, and two circles: by position (first or second along
  the line, left or right of the line of centres). The place depends on the two objects alone.
- a function with any of these: by its rank among all their intersections from left to right, as
  long as there are as many as when the point was placed. When there are more or fewer, the points
  placed together share out the intersections in order, each as near to its last place as can be.
- a circle with an ellipse, or two ellipses: the points placed together take the intersections
  nearest to their last places.

The last two need a search of the whole curve. While a slider moves, that is too slow for every
frame, so a point then looks near its last place first (``nearby``), and the search only decides
when a point disappears, returns or runs into another one, and once more when the slider rests.

An object is a pair of points (x, y), for the line through them, or a drawable: a circle, an arc,
an ellipse or a function. The drawables are only read for their math.
"""

from __future__ import annotations

import math
from itertools import permutations
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, cast

from expressions import compiled_expression
from utils.geometry.intersections.curve_shapes import FunctionShape, OpenShape, pair_size
from utils.geometry.intersections.dispatch import ordered_dispatch
from utils.geometry.intersections.drawn_shapes import (
    drawn_arc_shape,
    drawn_circle_shape,
    drawn_ellipse_shape,
    drawn_function_shape,
)
from utils.geometry.intersections.make_shapes import line_shape
from utils.geometry.intersections.shapes import CircleShape, EllipseShape, LineShape, PointShape
from utils.geometry.intersections.tolerances import Point2, distance_between, round_pair
from utils.geometry.object_intersections import find_object_intersections

# The classes of the objects whose intersections points can follow, besides pairs of points
FOLLOWED_FIGURES = ("Circle", "CircleArc", "Ellipse", "Function", "PiecewiseFunction")
_FUNCTIONS = ("Function", "PiecewiseFunction")

# How far (relative to the object's size) a followed point may be beyond the end of a segment or
# arc, and two objects apart, and still meet there: constructed inputs carry rounding errors, and a
# point must not blink while its figure moves.
_SLACK = 1e-9
# The same for a point placed at a reported intersection
_PLACED_SLACK = 1e-7
# The same for a segment that meets a function, whose places are found by rounding numbers
_LINE_SLACK = 1e-8
# More intersections than any drawing marks: all of them are needed to count them
_ALL_RESULTS = 100000
# Searches kept, so that a point of an unchanged pair costs nothing
_MAX_KEPT_SEARCHES = 200

# Steps of the secant method from a point's last place
_SECANT_STEPS = 25
# Part of a curve within which a place counts as near
_NEARBY = 0.1

Hits = List[Tuple[Point2, bool]]
_searches: Dict[str, Hits] = {}


def paired(inputs: Sequence[Any]) -> List[Any]:
    """The two objects of a flat list of inputs: neighbouring points make one line.

    Raises:
        ValueError: If the list does not hold two objects
    """
    figures: List[Any] = []
    index = 0
    while index < len(inputs):
        if _is_figure(inputs[index]):
            figures.append(inputs[index])
            index += 1
        elif index + 1 < len(inputs) and not _is_figure(inputs[index + 1]):
            figures.append((inputs[index], inputs[index + 1]))
            index += 2
        else:
            raise ValueError("a line needs two points")
    if len(figures) != 2:
        raise ValueError("an intersection needs two objects")
    return figures


def _is_figure(value: Any) -> bool:
    return hasattr(value, "get_class_name") and value.get_class_name() != "Point"


def are_two_figures(class_names: Sequence[str]) -> bool:
    """Whether inputs of these classes are two objects whose intersections a point can follow."""
    text = " ".join(class_names).replace("Point Point", "Line").split()
    return len(text) == 2 and all(name == "Line" or name in FOLLOWED_FIGURES for name in text)


def intersection_place(inputs: Sequence[Any], params: Mapping[str, Any]) -> Point2:
    """Where the intersection is now.

    Args:
        inputs: The two objects, a line given by two points
        params: ``which`` intersection it is and ``of`` how many (see the module); ``extended``, the
            positions (0, 1) of the objects that are whole lines and not segments; ``x_range`` for
            functions without bounds of their own; ``placed_together``,
            (which, place) of every point placed with this one, itself included; ``nearby``, True
            while a slider moves; ``hidden``, whether the point has no place now

    Raises:
        ValueError: If the objects do not meet there now (why, for the middle of a sentence)
    """
    first, second = _shapes(inputs, params)
    if isinstance(first, PointShape) or isinstance(second, PointShape):
        raise ValueError("one of them has no size")
    if _has_closed_form(first, second):
        place = _closed_form_place(first, second, int(params.get("which") or 0))
    else:
        place = _searched_place(_search_key(inputs, params), first, second, params)
    x, y = round_pair(place, pair_size(first, second))
    return x, y


def intersection_identity(inputs: Sequence[Any], params: Mapping[str, Any], place: Point2) -> Optional[Dict[str, Any]]:
    """The parameters ``which`` and ``of`` of the intersection at this place, or None if none is there."""
    first, second = _shapes(inputs, params)
    if isinstance(first, PointShape) or isinstance(second, PointShape):
        return None
    if not _has_closed_form(first, second):
        hits = _search(_search_key(inputs, params), first, second)
        nearest = min(range(len(hits)), key=lambda index: distance_between(hits[index][0], place), default=None)
        if nearest is None or not _is_at(hits[nearest][0], place, pair_size(first, second)):
            return None
        return {**params, "which": nearest, "of": len(hits)}
    for which in (0, 1):
        try:
            found = _closed_form_place(first, second, which)
        except ValueError:
            continue
        if _is_at(found, place, pair_size(first, second)):
            return {**params, "which": which}
    return None


def mirrored_identity(params: Mapping[str, Any]) -> Dict[str, Any]:
    """The same intersection once a reflection turned the order round."""
    last = int(params.get("of") or 2) - 1
    return {**params, "which": last - int(params.get("which") or 0)}


def _is_at(found: Point2, place: Point2, size: float) -> bool:
    slack = _PLACED_SLACK * size + _SLACK * max(abs(place[0]), abs(place[1]))
    return bool(distance_between(found, place) <= slack)


# ------------------- Shapes -------------------


def _shapes(inputs: Sequence[Any], params: Mapping[str, Any]) -> Tuple[OpenShape, OpenShape]:
    first, second = (_shape(figure, position, params) for position, figure in enumerate(paired(inputs)))
    first.name, second.name = "first", "second"
    if not _has_closed_form(first, second):
        return _with_slack(first), _with_slack(second)
    return first, second


def _shape(figure: Any, position: int, params: Mapping[str, Any]) -> OpenShape:
    if isinstance(figure, tuple):
        bounded = position not in (params.get("extended") or ())
        return cast(OpenShape, line_shape("", figure[0], figure[1], bounded))
    class_name = figure.get_class_name()
    if class_name == "Circle":
        return cast(OpenShape, drawn_circle_shape(figure))
    if class_name == "CircleArc":
        return cast(OpenShape, drawn_arc_shape(figure))
    if class_name == "Ellipse":
        return cast(OpenShape, drawn_ellipse_shape(figure))
    if class_name in _FUNCTIONS:
        left, right = _function_range(figure, params)
        return drawn_function_shape(figure, left, right)
    raise ValueError(f"no point follows the intersections of a {class_name}")


def _function_range(function: Any, params: Mapping[str, Any]) -> Tuple[float, float]:
    left, right = params.get("x_range") or (-math.inf, math.inf)
    if function.left_bound is not None:
        left = function.left_bound
    if function.right_bound is not None:
        right = function.right_bound
    if not (math.isfinite(left) and math.isfinite(right)):
        raise ValueError("there is no range of x to search")
    if not left < right:
        raise ValueError("the function is not drawn there")
    return float(left), float(right)


# ------------------- Lines, circles and arcs: by position -------------------


def _has_closed_form(first: OpenShape, second: OpenShape) -> bool:
    if isinstance(first, LineShape) or isinstance(second, LineShape):
        return not (isinstance(first, FunctionShape) or isinstance(second, FunctionShape))
    return isinstance(first, CircleShape) and isinstance(second, CircleShape)


def _closed_form_place(first: OpenShape, second: OpenShape, which: int) -> Point2:
    """One of the intersections of the whole lines and circles, if it is on the segments and arcs.

    Raises:
        ValueError: If it is not, or there is none
    """
    whole = _whole(first), _whole(second)
    places = [(hit.x, hit.y) for hit in ordered_dispatch(*whole).hits] or _touching_places(*whole)
    if not places:
        parallel = isinstance(first, LineShape) and isinstance(second, LineShape)
        raise ValueError("they are parallel" if parallel else "they do not meet")
    x, y = places[min(which, len(places) - 1)]
    for shape in (first, second):
        if isinstance(shape, LineShape) and shape.bounded:
            if not -_SLACK <= shape.parameter_of(x, y) <= 1 + _SLACK:
                raise ValueError("it would be beyond the end of a segment")
        elif isinstance(shape, CircleShape) and not _is_on_arc(shape, x, y):
            raise ValueError("it would be beyond the end of an arc")
    return x, y


def _is_on_arc(arc: CircleShape, x: float, y: float) -> bool:
    if arc.arc_start is None or arc.arc_sweep is None:
        return True
    beyond = (arc.angle_of(x, y) - arc.arc_start) % (2 * math.pi) - arc.arc_sweep
    return bool(beyond <= _SLACK or beyond >= 2 * math.pi - arc.arc_sweep - _SLACK)


def _whole(shape: OpenShape) -> OpenShape:
    """The line of a segment, the circle of an arc."""
    if isinstance(shape, LineShape):
        return LineShape(shape.name, (shape.x1, shape.y1), (shape.x2, shape.y2), bounded=False)
    if isinstance(shape, CircleShape):
        return CircleShape(shape.name, (shape.cx, shape.cy), shape.r)
    return shape


def _touching_places(first: OpenShape, second: OpenShape) -> List[Point2]:
    """Where two objects apart by no more than rounding errors touch."""
    if isinstance(first, CircleShape) and isinstance(second, CircleShape):
        dx, dy = second.cx - first.cx, second.cy - first.cy
        distance = math.hypot(dx, dy)
        gap = max(distance - first.r - second.r, abs(first.r - second.r) - distance)
        if distance == 0 or gap > _SLACK * max(first.r, second.r):
            return []
        # Inside the other circle, the smaller one touches it on the side away from its centre
        reach = first.r if distance > first.r or first.r > second.r else -first.r
        return [(first.cx + dx / distance * reach, first.cy + dy / distance * reach)]
    line, curve = (first, second) if isinstance(first, LineShape) else (second, first)
    if not isinstance(line, LineShape):
        return []
    if isinstance(curve, CircleShape):
        curve = EllipseShape(curve.name, (curve.cx, curve.cy), curve.r, curve.r)
    if not isinstance(curve, EllipseShape):
        return []
    (u1, v1), (u2, v2) = curve.to_unit(line.x1, line.y1), curve.to_unit(line.x2, line.y2)
    du, dv = u2 - u1, v2 - v1
    t = -(u1 * du + v1 * dv) / (du * du + dv * dv)
    return [line.point_at(t)] if math.hypot(u1 + t * du, v1 + t * dv) - 1 <= _SLACK else []


# ------------------- Functions and ellipses: by a search -------------------


def _with_slack(shape: OpenShape) -> OpenShape:
    """A segment a hair longer, so that rounding does not part it from a curve that it ends on."""
    if type(shape) is not LineShape or not shape.bounded:
        return shape
    return LineShape(shape.name, shape.point_at(-_LINE_SLACK), shape.point_at(1 + _LINE_SLACK))


def _search_key(inputs: Sequence[Any], params: Mapping[str, Any]) -> str:
    return repr([figure_signature(value) for value in inputs] + [params.get("extended"), params.get("x_range")])


def _search(key: str, first: OpenShape, second: OpenShape) -> Hits:
    """All the intersections, from left to right, and whether the objects only touch there."""
    hits = _searches.get(key)
    if hits is None:
        report = find_object_intersections(first, second, _ALL_RESULTS)
        hits = [((point["x"], point["y"]), bool(point.get("tangent"))) for point in report["points"]]
        if len(_searches) >= _MAX_KEPT_SEARCHES:
            _searches.clear()
        _searches[key] = hits
    return hits


def figure_signature(value: Any) -> Any:
    """Everything the shape of an input depends on."""
    if isinstance(value, tuple):
        return list(value)
    parameters = compiled_expression.parameter_values()
    names = value.parameter_names() if hasattr(value, "parameter_names") else ()
    if value.get_class_name() in _FUNCTIONS:
        breaks = [getattr(value, name, None) for name in ("point_discontinuities", "corner_points", "is_periodic")]
        return [value.get_state(), breaks, [parameters.get(name) for name in names]]
    if value.get_class_name() == "CircleArc":
        ends = [value.point1.x, value.point1.y, value.point2.x, value.point2.y]
        return [value.center_x, value.center_y, value.radius, ends, value.use_major_arc]
    if value.get_class_name() == "Ellipse":
        return [value.center.x, value.center.y, value.radius_x, value.radius_y, value.rotation_angle]
    if value.get_class_name() == "Circle":
        return [value.center.x, value.center.y, value.radius]
    return [value.get_state(), [parameters.get(name) for name in names]]


def _searched_place(key: str, first: OpenShape, second: OpenShape, params: Mapping[str, Any]) -> Point2:
    """The point's place by the quickest way that is sure of it.

    Raises:
        ValueError: If it has none
    """
    if params.get("nearby") and key not in _searches:
        nearby = _place_nearby(first, second, params)
        if nearby is not None:
            return nearby
    try:
        return _place_among(_search(key, first, second), first, second, params)
    except ValueError:
        # Right beside an asymptote the samples of the search can step over a place
        kept = _place_nearby(first, second, params)
        if kept is None:
            raise
        return kept


def _place_nearby(first: OpenShape, second: OpenShape, params: Mapping[str, Any]) -> Optional[Point2]:
    """The intersection next to the last place of a point that is not hidden, if no other point is there."""
    if params.get("hidden"):
        return None
    which = int(params.get("which") or 0)
    together = params.get("placed_together") or []
    last = next((place for position, place in together if position == which), None)
    if last is None:
        return None
    place = _root_nearby(first, second, last)
    if place is None:
        return None
    size = pair_size(first, second)
    taken = any(position != which and _is_at(other, place, size) for position, other in together)
    return None if taken else place


def _root_nearby(first: OpenShape, second: OpenShape, last: Point2) -> Optional[Point2]:
    """The intersection that the secant method finds from a place on or near one curve; None without."""
    curve, other, position, reach = _curve_to_walk(first, second, last)

    def gap(at: float) -> float:
        x, y = curve.point(at)
        value = other.implicit(x, y) if math.isfinite(y) else math.nan
        return value if math.isfinite(value) else math.nan

    scale = max(1.0, abs(position))
    before, here = position + 1e-6 * scale, position
    gap_before, gap_here = gap(before), gap(here)
    for _ in range(_SECANT_STEPS):
        if gap_here == 0 or abs(here - before) <= 1e-13 * scale:
            break
        if not gap_here != gap_before:
            return None
        before, gap_before, here = here, gap_here, here - gap_here * (here - before) / (gap_here - gap_before)
        gap_here = gap(here)
        if gap_here != gap_here or abs(here - position) > reach:
            return None
    x, y = curve.point(here)
    if abs(gap_here) > _SLACK * scale or curve.accepts(x, y) is None or other.accepts(x, y) is None:
        return None
    return x, y


def _curve_to_walk(first: OpenShape, second: OpenShape, last: Point2) -> Tuple[Any, Any, float, float]:
    """The curve given by a function of one number, the other object, that number at the place and how far to look."""
    for curve, other in ((first, second), (second, first)):
        if isinstance(curve, FunctionShape):
            return curve, other, last[0], _NEARBY * (curve.right - curve.left)
    ellipse, other = (first, second) if isinstance(first, EllipseShape) else (second, first)
    walked = cast(EllipseShape, ellipse)
    return _WalkedEllipse(walked), other, (walked.accepts(*last) or {})["angle"], _NEARBY * 2 * math.pi


class _WalkedEllipse:
    """An ellipse by its parametric angle."""

    def __init__(self, ellipse: EllipseShape) -> None:
        self.point = ellipse.point_at_angle
        self.accepts = ellipse.accepts


def _place_among(hits: Hits, first: OpenShape, second: OpenShape, params: Mapping[str, Any]) -> Point2:
    """The intersection of these that the point is.

    Raises:
        ValueError: If there is none, or too few for all the points placed together
    """
    if not hits:
        raise ValueError("they do not meet")
    which = int(params.get("which") or 0)
    functions = [shape for shape in (first, second) if isinstance(shape, FunctionShape)]
    # A wave that shifts gains intersections on one side as it loses them on the other
    ranked = bool(functions) and not any(shape.period for shape in functions)
    if ranked and len(hits) == params.get("of"):
        return hits[min(which, len(hits) - 1)][0]
    # Where the objects touch, two intersections have become one
    places = [place for place, touch in hits for _ in range(2 if touch else 1)]
    if ranked and len(places) == params.get("of"):
        return places[min(which, len(places) - 1)]
    together = sorted(params.get("placed_together") or [])
    if not together:
        return places[min(which, len(places) - 1)]
    own = [position for position, _ in together].index(which)
    last_places = [place for _, place in together]
    if last_places[own] in places:
        return last_places[own]  # nothing moved: no sharing out moves less than staying does
    shared = _shared_in_order(last_places, places) if functions else _shared_by_distance(last_places, places)
    index = shared[own]
    if index is None:
        raise ValueError("they meet in fewer points")
    return places[index]


def _shared_in_order(last_places: Sequence[Point2], places: Sequence[Point2]) -> List[Optional[int]]:
    """For each point its new place, by index, keeping their order, with the least movement in all.

    As many points as possible get a place; None for one without.
    """
    if len(last_places) > len(places):
        chosen: List[Optional[int]] = [None] * len(last_places)
        for index, position in enumerate(_shared_in_order(places, last_places)):
            chosen[cast(int, position)] = index
        return chosen
    # costs[i][j]: the least movement of the first i points among the first j places
    costs: List[List[float]] = [[0.0] * (len(places) + 1)]
    for i, last in enumerate(last_places):
        row = [math.inf]
        for j, place in enumerate(places):
            row.append(min(row[j], costs[i][j] + distance_between(last, place)))
        costs.append(row)
    result: List[Optional[int]] = []
    j = len(places)
    for i in range(len(last_places), 0, -1):
        while costs[i][j - 1] == costs[i][j]:
            j -= 1
        j -= 1
        result.append(j)
    result.reverse()
    return result


def _shared_by_distance(last_places: Sequence[Point2], places: Sequence[Point2]) -> List[Optional[int]]:
    """For each point its new place, by index, with the least movement in all; None for one without."""
    slots: List[Optional[int]] = list(range(len(places)))
    slots.extend([None] * (len(last_places) - len(places)))
    best: List[Optional[int]] = []
    least = math.inf
    for order in permutations(slots, len(last_places)):
        moves = [distance_between(last, places[slot]) for last, slot in zip(last_places, order) if slot is not None]
        if sum(moves) < least:
            best, least = list(order), sum(moves)
    return best
