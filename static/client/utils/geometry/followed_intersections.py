"""Which intersection of two objects a placed point is, found again after the objects changed.

Two objects can meet several times, so the point remembers which meeting it is:

- a line with a line, circle, arc or ellipse, and two circles: by position (first or second along
  the line, left or right of the line of centres). The place depends on the two objects alone.
- any other pair: a function or a polygon with anything, an ellipse with a circle or an ellipse.
  They can meet many times, and the number changes, so their intersections are tracked from one
  change to the next (tracked_intersections.py) by IntersectionTracker, which needs their state
  before the change. ``crossings_now`` finds them all.

An object is a pair of points (x, y), for the line through them, or a drawable: a circle, an arc,
an ellipse, a function or a polygon. The drawables are only read for their math.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, cast

from expressions import compiled_expression
from utils.geometry.intersections.curve_shapes import OpenShape, Shape, pair_size
from utils.geometry.intersections.dispatch import ordered_dispatch
from utils.geometry.intersections.drawn_shapes import (
    POLYGON_CLASSES,
    drawn_arc_shape,
    drawn_circle_shape,
    drawn_ellipse_shape,
    drawn_function_shape,
    drawn_polygon_shape,
)
from utils.geometry.intersections.make_shapes import line_shape
from utils.geometry.intersections.shapes import CircleShape, EllipseShape, LineShape, PointShape
from utils.geometry.intersections.tolerances import Point2, distance_between, round_pair
from utils.geometry.intersections.walks import Crossing, Walk, walk_of
from utils.geometry.object_intersections import find_object_intersections

# The classes of the objects whose intersections points can follow, besides pairs of points
_FUNCTIONS = ("Function", "PiecewiseFunction")
FOLLOWED_FIGURES = ("Circle", "CircleArc", "Ellipse", *_FUNCTIONS, *POLYGON_CLASSES)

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

# The places, and whether the objects overlap somewhere
_searches: Dict[str, Tuple[List[Point2], bool]] = {}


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


def is_told_by_position(inputs: Sequence[Any]) -> bool:
    """Whether a formula tells the intersections of the two objects apart; otherwise they are tracked."""
    kinds = []
    for figure in paired(inputs):
        class_name = "Line" if isinstance(figure, tuple) else str(figure.get_class_name())
        kinds.append("Circle" if class_name == "CircleArc" else class_name)
    if any(kind in _FUNCTIONS or kind in POLYGON_CLASSES for kind in kinds):
        return False
    return "Line" in kinds or kinds == ["Circle", "Circle"]


def intersection_place(inputs: Sequence[Any], params: Mapping[str, Any]) -> Point2:
    """Where one of the intersections that are told by position is now.

    Args:
        inputs: The two objects, a line given by two points
        params: ``which`` intersection it is, and ``extended``, the positions (0, 1) of the objects
            that are whole lines and not segments

    Raises:
        ValueError: If the objects do not meet there now (why, for the middle of a sentence)
    """
    first, second = _shapes(inputs, params)
    x, y = round_pair(_closed_form_place(first, second, int(params.get("which") or 0)), pair_size(first, second))
    return x, y


def intersection_identity(inputs: Sequence[Any], params: Mapping[str, Any], place: Point2) -> Optional[Dict[str, Any]]:
    """The parameters with ``which`` intersection it is at this place, or None if none is there."""
    try:
        first, second = _shapes(inputs, params)
        if is_told_by_position(inputs):
            places = _places_by_position(first, second)
        else:
            places = dict(enumerate(_search(_search_key(inputs, params), first, second)[0]))
    except ValueError:
        return None
    size = pair_size(first, second)
    near = [which for which, found in places.items() if is_at(found, place, size)]
    if not near:
        # Right beside a pole or the edge of a logarithm the wider search can step over a place
        missed = not is_told_by_position(inputs) and _meet_near(walk_of(first, second), place, size)
        return {**params, "which": len(places)} if missed else None
    return {**params, "which": min(near, key=lambda which: distance_between(places[which], place))}


def _meet_near(walk: Walk, place: Point2, size: float) -> bool:
    here = walk.crossing_near(Crossing(walk.parameter_of(*place), place[0], place[1], 0), size)
    return here is not None and is_at((here.x, here.y), place, size)


def both_places(inputs: Sequence[Any], params: Mapping[str, Any]) -> Dict[int, Point2]:
    """Where both intersections are, for two objects whose intersections are told by position, as far as they exist."""
    try:
        return _places_by_position(*_shapes(inputs, params))
    except ValueError:
        return {}


def _places_by_position(first: Shape, second: Shape) -> Dict[int, Point2]:
    places: Dict[int, Point2] = {}
    for which in (0, 1):
        try:
            places[which] = _closed_form_place(first, second, which)
        except ValueError:
            continue
    return places


def walk_now(inputs: Sequence[Any], params: Mapping[str, Any]) -> Walk:
    """The walk past the intersections of two objects whose intersections are tracked.

    Args:
        params: As for ``intersection_place``, with ``x_range`` for functions without bounds of their own

    Raises:
        ValueError: If one of them has no size, or a function no range, now
    """
    return walk_of(*_shapes(inputs, params))


def crossings_now(inputs: Sequence[Any], params: Mapping[str, Any], walk: Walk) -> List[Crossing]:
    """All the intersections in the order of the walk."""
    found: List[Crossing] = walk.crossings(_search(_search_key(inputs, params), walk.walked, walk.other)[0])
    return found


def overlap_now(inputs: Sequence[Any], params: Mapping[str, Any], walk: Walk) -> bool:
    """Whether the two objects run along each other somewhere, instead of meeting in single points."""
    return _search(_search_key(inputs, params), walk.walked, walk.other)[1]


def mirrored_identity(params: Mapping[str, Any]) -> Dict[str, Any]:
    """The same intersection, one of two, once a reflection turned the order round."""
    return {**params, "which": 1 - int(params.get("which") or 0)}


def is_at(found: Point2, place: Point2, size: float) -> bool:
    slack = _PLACED_SLACK * size + _SLACK * max(abs(place[0]), abs(place[1]))
    return bool(distance_between(found, place) <= slack)


# ------------------- Shapes -------------------


def _shapes(inputs: Sequence[Any], params: Mapping[str, Any]) -> Tuple[Shape, Shape]:
    """Both objects as shapes.

    Raises:
        ValueError: If one has no size, or a function no range, now
    """
    first, second = (_shape(figure, position, params) for position, figure in enumerate(paired(inputs)))
    if isinstance(first, PointShape) or isinstance(second, PointShape):
        raise ValueError("one of them has no size")
    first.name, second.name = "first", "second"
    if is_told_by_position(inputs):
        return first, second
    return _with_slack(first), _with_slack(second)


def _shape(figure: Any, position: int, params: Mapping[str, Any]) -> Shape:
    if isinstance(figure, tuple):
        bounded = position not in (params.get("extended") or ())
        return line_shape("", figure[0], figure[1], bounded)
    class_name = figure.get_class_name()
    if class_name == "Circle":
        return drawn_circle_shape(figure)
    if class_name == "CircleArc":
        return drawn_arc_shape(figure)
    if class_name == "Ellipse":
        return drawn_ellipse_shape(figure)
    if class_name in POLYGON_CLASSES:
        return drawn_polygon_shape(figure)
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


def _closed_form_place(first: Shape, second: Shape, which: int) -> Point2:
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


def _whole(shape: Shape) -> OpenShape:
    """The line of a segment, the circle of an arc."""
    if isinstance(shape, LineShape):
        return LineShape(shape.name, (shape.x1, shape.y1), (shape.x2, shape.y2), bounded=False)
    if isinstance(shape, CircleShape):
        return CircleShape(shape.name, (shape.cx, shape.cy), shape.r)
    return cast(OpenShape, shape)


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


# ------------------- Functions, polygons and ellipses: by a search -------------------


def _with_slack(shape: Shape) -> Shape:
    """A segment a hair longer, so that rounding does not part it from a curve that it ends on."""
    if type(shape) is not LineShape or not shape.bounded:
        return shape
    return LineShape(shape.name, shape.point_at(-_LINE_SLACK), shape.point_at(1 + _LINE_SLACK))


def _search_key(inputs: Sequence[Any], params: Mapping[str, Any]) -> str:
    return repr([figure_signature(value) for value in inputs] + [params.get("extended"), params.get("x_range")])


def _search(key: str, first: Shape, second: Shape) -> Tuple[List[Point2], bool]:
    """All the intersections, from left to right, and whether the objects overlap."""
    found = _searches.get(key)
    if found is None:
        report = find_object_intersections(first, second, _ALL_RESULTS)
        places = [(point["x"], point["y"]) for point in report["points"]]
        if len(_searches) >= _MAX_KEPT_SEARCHES:
            _searches.clear()
        found = places, bool(report["overlaps"])
        _searches[key] = found
    return found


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
    if value.get_class_name() in POLYGON_CLASSES:
        return [[point.x, point.y] for point in value.get_vertices()]
    return [value.get_state(), [parameters.get(name) for name in names]]
