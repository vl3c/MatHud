"""Whether a curve is smooth at a point, or has a corner, a jump or a cusp there.

A central difference averages the two sides of a point, so it gives abs(x) the slope 0 at
x = 0. Here the secants to each side are compared over three shrinking steps instead:

- smooth: the two sides approach the same direction as the step shrinks;
- corner: the velocity changes by the same vector and the angle between the sides stays;
- jump: the curve point stays away from its neighbours, however short the step;
- cusp: the two sides approach the same line, but the curve turns back along it
  (sqrt(abs(x)) at 0, or r = abs(sin(θ)) at the pole), so the line is the tangent.

A graph y = f(x) is the curve (x, f(x)). Where a curve comes to rest, as (t^2, t^3) does at
t = 0, these steps are too short to tell and local_shape answers smooth;
turns_where_velocity_vanishes looks for a corner there over longer steps.
"""

from __future__ import annotations

import math
from typing import Any, Callable, List, NamedTuple, Optional, Tuple

Vec = Tuple[float, float]

SMOOTH = "smooth"
CORNER = "corner"
JUMP = "jump"
CUSP = "cusp"

# Steps relative to max(1, |t|), shortest first. The shortest is twice the step of
# numerical_derivative_at: a corner within that step of t spoils the central difference,
# and still shows here with at least half its size.
_STEPS = (2e-7, 2e-6, 2e-5)

# A smooth curve's difference between the sides shrinks a hundredfold over _STEPS, rounding
# errors grow a hundredfold, and a corner's difference stays within this factor
_STEADY_FACTOR = 2.0

# Over one tenfold change of the step a corner's difference stays within this factor: the
# curve's bend shows at the longer steps, a corner beside t at the shortest. The difference
# of abs(x)^1.1, which is smooth, and of abs(x)^0.9, a cusp, changes by 1.26 each time.
_STEADY_DECADE_FACTOR = 1.1

# Over a tenfold shorter step the angle at a corner keeps at least this part of its size (a
# corner beside t can halve it); a smooth curve's and most cusps' angle falls below it
_KEPT_ANGLE = 0.4

# A cusp's angle shrinks at least by this factor for a tenfold shorter step
_CUSP_ANGLE_FACTOR = 0.9

# A continuous curve comes closer as the step shrinks: over _STEPS even x^(1/7) halves its distance
_JUMP_FACTOR = 1.25

# Halvings of the shortest step that a jump must survive; a fast oscillation does not
_JUMP_HALVINGS = 20

# A jump smaller than this part of the longest move seen is rounding: cos(π/2) is 6e-17, so
# r = sqrt(max(0, cos(2θ))) is 8e-9 instead of 0 at π/4, where the curve stops
_MIN_JUMP_RATIO = 0.01

# A side slower than this part of the other side's speed is at rest up to rounding
_RESTING_SPEED_RATIO = 1e-8

# Longer steps for a point where the velocity vanishes: over _STEPS a curve such as
# (cos(t)*abs(cos(t)), sin(t)*abs(sin(t))) moves less than the rounding of its coordinates
_VANISHING_VELOCITY_STEPS = (1e-4, 1e-3, 1e-2)

# Sine of the smallest angle between the two sides that counts as a corner. A graph only needs
# to rise above rounding: 1e6*abs(x) is steep, so its sides are nearly parallel. A curve that
# retraces itself, such as (cos(t), abs(sin(t))) at π, shows an angle as large as the rounding
# of t when t is written with a few digits.
_MIN_GRAPH_CORNER_SINE = 1e-8
_MIN_CURVE_CORNER_SINE = 1e-5

# Smallest change of velocity at a corner, as a part of the slower side's speed. x*abs(x) is
# smooth, but beside 0 its slope changes by up to four times the distance to 0.
_MIN_VELOCITY_CHANGE = 1e-5


class LocalShape(NamedTuple):
    """The kind of point, the travel direction before and after it, and a cusp's tangent direction."""

    kind: str
    before: Optional[Vec] = None
    after: Optional[Vec] = None
    cusp_direction: Optional[Vec] = None


class _Secants(NamedTuple):
    """Mean velocity over one step before and one step after the point, and the distances covered."""

    before: Vec
    after: Vec
    distance_before: float
    distance_after: float


def unit_vector(vector: Vec) -> Optional[Vec]:
    """The vector scaled to length 1, or None when it is zero or not finite."""
    length = math.hypot(vector[0], vector[1])
    if length == 0.0 or not math.isfinite(length):
        return None
    return vector[0] / length, vector[1] / length


def graph_shape(function: Callable[[float], float], x: float) -> LocalShape:
    """The shape of the graph y = function(x) at x."""
    return local_shape(lambda value: (value, function(value)), x, _MIN_GRAPH_CORNER_SINE)


def local_shape(
    position: Callable[[float], Any], t: float, min_corner_sine: float = _MIN_CURVE_CORNER_SINE
) -> LocalShape:
    """The shape of the curve position(t) -> (x, y) at t.

    A curve that cannot be evaluated on both sides counts as smooth: there is nothing to compare.
    """
    secants: List[_Secants] = []
    for relative_step in _STEPS:
        pair = _secants_at(position, t, relative_step * max(1.0, abs(t)))
        if pair is None:
            return LocalShape(SMOOTH)
        secants.append(pair)

    if _is_jump(position, t, secants):
        return LocalShape(JUMP)
    if _one_side_rests(secants[0]):
        return LocalShape(SMOOTH)
    befores = [unit_vector(pair.before) for pair in secants]
    afters = [unit_vector(pair.after) for pair in secants]
    sines: List[float] = []
    for before, after in zip(befores, afters):
        if before is None or after is None:
            return LocalShape(SMOOTH)
        sines.append(abs(_cross(before, after)))
    if _is_corner(secants, sines, min_corner_sine):
        return LocalShape(CORNER, befores[1], afters[1])
    direction = _cusp_direction(secants, sines, min_corner_sine)
    if direction is not None:
        return LocalShape(CUSP, befores[1], afters[1], direction)
    return LocalShape(SMOOTH, befores[1], afters[1])


def turns_where_velocity_vanishes(position: Callable[[float], Any], t: float) -> bool:
    """Whether a curve that comes to rest at t leaves in another direction, so has a corner there.

    local_shape compares velocities, and both are zero at such a point. The angle between
    the two sides is compared instead: it stays the same at a corner and shrinks elsewhere.
    """
    sines: List[float] = []
    for relative_step in _VANISHING_VELOCITY_STEPS:
        pair = _secants_at(position, t, relative_step * max(1.0, abs(t)))
        before = None if pair is None else unit_vector(pair.before)
        after = None if pair is None else unit_vector(pair.after)
        if before is None or after is None:
            return False
        sines.append(abs(_cross(before, after)))
    return min(sines) >= _MIN_CURVE_CORNER_SINE and _is_steady(sines, _STEADY_FACTOR)


def _secants_at(position: Callable[[float], Any], t: float, step: float) -> Optional[_Secants]:
    try:
        x, y = position(t)
        left_x, left_y = position(t - step)
        right_x, right_y = position(t + step)
        # Divide by the representable steps, as numerical_derivative_at does
        back, ahead = t - (t - step), (t + step) - t
        before = ((x - left_x) / back, (y - left_y) / back)
        after = ((right_x - x) / ahead, (right_y - y) / ahead)
    except Exception:
        return None
    for value in before + after:
        if not math.isfinite(value):
            return None
    return _Secants(before, after, math.hypot(x - left_x, y - left_y), math.hypot(right_x - x, right_y - y))


def _is_jump(position: Callable[[float], Any], t: float, secants: List[_Secants]) -> bool:
    """On one side the distance to the point stays the same as the step shrinks."""
    step = _STEPS[0] * max(1.0, abs(t))
    before = [pair.distance_before for pair in secants]
    after = [pair.distance_after for pair in secants]
    smallest_jump = _MIN_JUMP_RATIO * max(before + after)
    for distances, start in ((before, t - step), (after, t)):
        if min(distances) >= smallest_jump and _is_steady(distances, _JUMP_FACTOR):
            if _jumps_between(position, start, start + step):
                return True
    return False


def _jumps_between(position: Callable[[float], Any], start: float, end: float) -> bool:
    """Halve the range around the longest move: a jump keeps its size, a continuous move shrinks."""
    try:
        first, last = position(start), position(end)
        distance = math.hypot(last[0] - first[0], last[1] - first[1])
        remaining = distance
        for _ in range(_JUMP_HALVINGS):
            middle_t = (start + end) / 2
            middle = position(middle_t)
            to_middle = math.hypot(middle[0] - first[0], middle[1] - first[1])
            from_middle = math.hypot(last[0] - middle[0], last[1] - middle[1])
            if to_middle >= from_middle:
                end, last, remaining = middle_t, middle, to_middle
            else:
                start, first, remaining = middle_t, middle, from_middle
        return remaining >= distance / 2
    except Exception:
        return False


def _one_side_rests(pair: _Secants) -> bool:
    """Whether the curve only arrives at the point or only leaves it, such as max(0, sin(θ)) at π."""
    before, after = math.hypot(*pair.before), math.hypot(*pair.after)
    return min(before, after) <= _RESTING_SPEED_RATIO * max(before, after)


def _is_corner(secants: List[_Secants], sines: List[float], min_corner_sine: float) -> bool:
    """The velocity changes by the same vector over every step, and the angle does not close."""
    if min(sines[1], sines[2]) < min_corner_sine:
        return False
    if sines[0] < _KEPT_ANGLE * sines[1] or sines[1] < _KEPT_ANGLE * sines[2]:
        return False
    changes = [(pair.after[0] - pair.before[0], pair.after[1] - pair.before[1]) for pair in secants]
    if min(_dot(changes[0], changes[1]), _dot(changes[1], changes[2])) <= 0.0:
        return False
    sizes = [math.hypot(change[0], change[1]) for change in changes]
    if sizes[1] < _MIN_VELOCITY_CHANGE * min(math.hypot(*secants[1].before), math.hypot(*secants[1].after)):
        return False
    return _is_steady(sizes, _STEADY_FACTOR) and (
        _is_steady(sizes[:2], _STEADY_DECADE_FACTOR) or _is_steady(sizes[1:], _STEADY_DECADE_FACTOR)
    )


def _cusp_direction(secants: List[_Secants], sines: List[float], min_corner_sine: float) -> Optional[Vec]:
    """The common line of two sides that run opposite ways, at once or more nearly so the shorter the step.

    None as well where the velocity vanishes: rounding decides the directions there.
    """
    for pair in secants:
        if _dot(pair.before, pair.after) >= 0.0:
            return None
    closing = sines[0] <= _CUSP_ANGLE_FACTOR * sines[1] and sines[1] <= _CUSP_ANGLE_FACTOR * sines[2]
    if not closing and max(sines) >= min_corner_sine:
        return None
    shortest, longest = secants[0], secants[2]
    if math.hypot(*shortest.before) < math.hypot(*longest.before) / _STEADY_FACTOR:
        return None
    if math.hypot(*shortest.after) < math.hypot(*longest.after) / _STEADY_FACTOR:
        return None
    before, after = unit_vector(shortest.before), unit_vector(shortest.after)
    if before is None or after is None:
        return None
    return unit_vector((after[0] - before[0], after[1] - before[1]))


def _is_steady(values: List[float], factor: float) -> bool:
    """Whether the values are positive and within this factor of each other."""
    return min(values) > 0.0 and max(values) <= factor * min(values)


def _dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _cross(a: Vec, b: Vec) -> float:
    return a[0] * b[1] - a[1] * b[0]
