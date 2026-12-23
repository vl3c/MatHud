"""Points that stay on a curve: where a parameter puts them, and where they slide when moved.

The parameter is that of the tangent tools: x for a function, t or θ for a parametric or polar
curve, the angle for a circle, an arc or an ellipse. A segment runs from 0 at its first end to 1 at
its second. A point is only where the curve is drawn: not beyond the end of an arc or a segment,
nor outside the range of a function that has one.

The curves are drawables that are only read for their math, a segment is its two ends (x, y): no
browser imports.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from utils.geometry.tangents import MAX_TANGENT_MAGNITUDE, TANGENT_CURVES

Vec = Tuple[float, float]

# The curves a point can be on, besides a segment, and what their parameter is called
POINT_CURVES: Dict[str, str] = {**TANGENT_CURVES, "PiecewiseFunction": "x", "CircleArc": "angle"}
# What the parameter of a segment is called
SEGMENT_PARAMETER = "t"

GRAPHS = ("Function", "PiecewiseFunction")
_CURVES_WITH_A_RANGE = ("ParametricFunction", "PolarFunction")
_FULL_TURN = 2 * math.pi
# Sines and cosines below this are 0 but for rounding
_NO_LENGTH = 1e-15
# How far beyond an end of its range (relative to the range) a parameter still means the end
_ROUNDING = 1e-9
# Places looked at along a curve before the nearest one is found exactly, and how often the
# stretch around it is made smaller then (by the golden section, to about 1e-12 of its length)
_PLACES_TRIED = 720
_NARROWING_STEPS = 60
_GOLDEN = (math.sqrt(5) - 1) / 2


def is_segment(inputs: Sequence[Any]) -> bool:
    """Whether the curve is given by the two ends of a segment."""
    return len(inputs) == 2


def is_graph(inputs: Sequence[Any]) -> bool:
    """Whether the curve is a function's graph, whose parameter is x."""
    return not is_segment(inputs) and inputs[0].get_class_name() in GRAPHS


def is_round(inputs: Sequence[Any]) -> bool:
    """Whether the curve is a circle, an arc or an ellipse, whose parameter is an angle."""
    return not is_segment(inputs) and inputs[0].get_class_name() in ("Circle", "CircleArc", "Ellipse")


def parameter_name(inputs: Sequence[Any]) -> str:
    """What the place on the curve is called: x, t, θ or angle."""
    return SEGMENT_PARAMETER if is_segment(inputs) else POINT_CURVES[inputs[0].get_class_name()]


def parameter_range(inputs: Sequence[Any], start: float) -> Tuple[Optional[float], Optional[float]]:
    """From where to where a point can run along the curve: on a closed one half a turn to both sides.

    A function without a bound on one side has None there.
    """
    if is_segment(inputs):
        return 0.0, 1.0
    [curve] = inputs
    class_name = curve.get_class_name()
    if class_name in GRAPHS:
        return curve.left_bound, curve.right_bound
    if class_name in _CURVES_WITH_A_RANGE:
        return float(curve.t_min), float(curve.t_max)
    if class_name == "CircleArc":
        return _arc_ends(curve)
    return start - _FULL_TURN / 2, start + _FULL_TURN / 2


def place_on_curve(inputs: Sequence[Any], parameter: float) -> Vec:
    """The point of the curve at the parameter.

    Raises:
        ValueError: If the curve has no point there (why, for the middle of a sentence)
    """
    if is_segment(inputs):
        (ax, ay), (bx, by) = inputs
        t = _within(parameter, 0.0, 1.0, SEGMENT_PARAMETER, "the segment")
        return ax + (bx - ax) * t, ay + (by - ay) * t
    [curve] = inputs
    class_name = curve.get_class_name()
    if class_name in GRAPHS:
        return _place_on_graph(curve, parameter)
    if class_name in _CURVES_WITH_A_RANGE:
        return _place_on_parametric_curve(curve, parameter)
    if class_name == "CircleArc" and _beyond_arc(curve, parameter) > _ROUNDING * _FULL_TURN:
        start, end = _arc_ends(curve)
        raise ValueError(f"the arc runs from angle {start:.6g} to {end:.6g}, so it has no point at {parameter:.6g}")
    return _place_on_round_curve(curve, parameter)


def slid_parameter(inputs: Sequence[Any], place: Vec, parameter: float) -> float:
    """The parameter of a point that was at ``parameter`` and is moved to a place.

    On a function it keeps the new x, within the function's range. On any other curve it is the
    nearest place.
    """
    if is_segment(inputs):
        return _along_segment(inputs[0], inputs[1], place)
    [curve] = inputs
    class_name = curve.get_class_name()
    if class_name in GRAPHS:
        return _clamped(place[0], curve.left_bound, curve.right_bound)
    if class_name in _CURVES_WITH_A_RANGE:
        return _nearest(lambda t: _place_on_parametric_curve(curve, t), curve.t_min, curve.t_max, place, parameter)
    if class_name == "Ellipse":
        nearest = _nearest(lambda t: _place_on_round_curve(curve, t), 0.0, _FULL_TURN, place, parameter)
        return nearest % _FULL_TURN
    center = _center(curve)
    if place == center:
        return parameter
    angle = math.atan2(place[1] - center[1], place[0] - center[0]) % _FULL_TURN
    return _onto_arc(curve, angle) if class_name == "CircleArc" else angle


def _within(value: float, low: Optional[float], high: Optional[float], letter: str, curve: str) -> float:
    """The value, or the end of the range it is beyond by no more than rounding.

    Raises:
        ValueError: If it is outside the range
    """
    inside = _clamped(value, low, high)
    size = max(1.0, abs(low or 0.0), abs(high or 0.0))
    if abs(value - inside) > _ROUNDING * size:
        start = f" from {low:.6g}" if low is not None else ""
        end = f" to {high:.6g}" if high is not None else ""
        raise ValueError(f"{curve} runs{start}{end} only, so it has no point at {letter} = {value:.6g}")
    return inside


def _clamped(value: float, low: Optional[float], high: Optional[float]) -> float:
    if low is not None and value < low:
        return float(low)
    if high is not None and value > high:
        return float(high)
    return value


def _place_on_graph(function: Any, x: float) -> Vec:
    x = _within(x, function.left_bound, function.right_bound, "x", str(function.name))
    try:
        y = float(function.function(x))
    except Exception:
        y = math.nan
    if not math.isfinite(y) or abs(y) > MAX_TANGENT_MAGNITUDE:
        raise ValueError(f"{function.name} has no value at x = {x:.6g}")
    return x, y


def _place_on_parametric_curve(curve: Any, t: float) -> Vec:
    letter = POINT_CURVES[curve.get_class_name()]
    t = _within(t, curve.t_min, curve.t_max, letter, str(curve.name))
    try:
        x, y = curve.evaluate(t)
        x, y = float(x), float(y)
    except Exception:
        x = y = math.nan
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"{curve.name} has no point at {letter} = {t:.6g}")
    return x, y


def _place_on_round_curve(curve: Any, angle: float) -> Vec:
    """On a circle or an arc, or on an ellipse, where the angle is counted in its own turned frame."""
    cx, cy = _center(curve)
    along, across = _direction(angle)
    if curve.get_class_name() != "Ellipse":
        return cx + curve.radius * along, cy + curve.radius * across
    u, v = curve.radius_x * along, curve.radius_y * across
    cos, sin = _direction(math.radians(curve.rotation_angle))
    return cx + cos * u - sin * v, cy + sin * u + cos * v


def _direction(angle: float) -> Vec:
    """The cosine and the sine, which are 0 at a quarter turn and not 6e-17."""
    cos, sin = math.cos(angle), math.sin(angle)
    return 0.0 if abs(cos) < _NO_LENGTH else cos, 0.0 if abs(sin) < _NO_LENGTH else sin


def _center(curve: Any) -> Vec:
    if curve.get_class_name() == "CircleArc":
        return float(curve.center_x), float(curve.center_y)
    return float(curve.center.x), float(curve.center.y)


def _arc_ends(arc: Any) -> Vec:
    """The angles between which the arc runs counterclockwise, the first one from 0 to a full turn."""
    start, sweep = arc.start_and_sweep()
    if sweep < 0:
        start, sweep = start + sweep, -sweep
    start %= _FULL_TURN
    return start, start + sweep


def _beyond_arc(arc: Any, angle: float) -> float:
    """How far the angle is past the nearer end of the arc; 0 on the arc."""
    start, end = _arc_ends(arc)
    past_start = (angle - start) % _FULL_TURN
    return max(0.0, min(past_start - (end - start), _FULL_TURN - past_start))


def _onto_arc(arc: Any, angle: float) -> float:
    start, end = _arc_ends(arc)
    past_start = (angle - start) % _FULL_TURN
    if past_start <= end - start:
        return angle
    return end if past_start - (end - start) <= _FULL_TURN - past_start else start


def _along_segment(first: Vec, second: Vec, place: Vec) -> float:
    dx, dy = second[0] - first[0], second[1] - first[1]
    squared = dx * dx + dy * dy
    if squared == 0:
        return 0.0
    return _clamped(((place[0] - first[0]) * dx + (place[1] - first[1]) * dy) / squared, 0.0, 1.0)


def _nearest(place_at: Callable[[float], Vec], low: float, high: float, place: Vec, parameter: float) -> float:
    """The parameter from low to high whose place is nearest; the present one where there is none."""

    def distance(t: float) -> float:
        try:
            x, y = place_at(t)
        except ValueError:
            return math.inf
        return math.hypot(x - place[0], y - place[1])

    step = (high - low) / _PLACES_TRIED
    tried: List[Tuple[float, float]] = [
        (distance(low + index * step), low + index * step) for index in range(_PLACES_TRIED)
    ]
    tried.append((distance(high), high))
    least, nearest = min(tried)
    if distance(parameter) <= least:
        return parameter
    left, right = max(low, nearest - step), min(high, nearest + step)
    for _ in range(_NARROWING_STEPS):
        first, second = right - _GOLDEN * (right - left), left + _GOLDEN * (right - left)
        if distance(first) <= distance(second):
            right = second
        else:
            left = first
    middle = (left + right) / 2
    return middle if distance(middle) < least else nearest
