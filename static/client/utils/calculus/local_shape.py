"""Whether a curve is smooth at a point, or has a corner, a jump or a cusp there.

A central difference averages the two sides of a point, so it gives abs(x) the slope 0 at
x = 0. Here the secants to each side are compared over three shrinking steps instead:

- smooth: the two sides approach the same direction as the step shrinks;
- corner: the difference between the two sides stays the same;
- jump: the curve point stays away from its neighbours, however short the step;
- cusp: the two sides approach the same line, but the curve turns back along it
  (sqrt(abs(x)) at 0), so the line is the tangent.

A graph y = f(x) is the curve (x, f(x)).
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

# A continuous curve comes closer as the step shrinks: over _STEPS even x^(1/7) halves its distance
_JUMP_FACTOR = 1.25

# Longer steps for a point where the velocity vanishes: over _STEPS a curve such as
# (cos(t)*abs(cos(t)), sin(t)*abs(sin(t))) moves less than the rounding of its coordinates
_VANISHING_VELOCITY_STEPS = (1e-4, 1e-3, 1e-2)

# Sine of the smallest angle between the two sides that counts as a corner
_MIN_CORNER_SINE = 1e-6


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


def local_shape(position: Callable[[float], Any], t: float) -> LocalShape:
    """The shape of the curve position(t) -> (x, y) at t.

    A curve that cannot be evaluated on both sides counts as smooth: there is nothing to compare.
    """
    secants: List[_Secants] = []
    for relative_step in _STEPS:
        pair = _secants_at(position, t, relative_step * max(1.0, abs(t)))
        if pair is None:
            return LocalShape(SMOOTH)
        secants.append(pair)

    middle = secants[1]
    before, after = unit_vector(middle.before), unit_vector(middle.after)
    if _is_jump(secants):
        return LocalShape(JUMP)
    if before is None or after is None:
        return LocalShape(SMOOTH)
    if _is_corner(secants, abs(_cross(before, after))):
        return LocalShape(CORNER, before, after)
    direction = _cusp_direction(secants)
    if direction is not None:
        return LocalShape(CUSP, before, after, direction)
    return LocalShape(SMOOTH, before, after)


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
    return min(sines) >= _MIN_CORNER_SINE and _is_steady(sines, _STEADY_FACTOR)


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


def _is_jump(secants: List[_Secants]) -> bool:
    """On one side the distance to the point stays the same as the step shrinks."""
    return _is_steady([pair.distance_before for pair in secants], _JUMP_FACTOR) or _is_steady(
        [pair.distance_after for pair in secants], _JUMP_FACTOR
    )


def _is_corner(secants: List[_Secants], corner_sine: float) -> bool:
    """The velocity changes by the same vector over every step, and not only in speed."""
    if corner_sine < _MIN_CORNER_SINE:
        return False
    changes = [(pair.after[0] - pair.before[0], pair.after[1] - pair.before[1]) for pair in secants]
    if min(_dot(changes[0], changes[1]), _dot(changes[1], changes[2])) <= 0.0:
        return False
    return _is_steady([math.hypot(change[0], change[1]) for change in changes], _STEADY_FACTOR)


def _cusp_direction(secants: List[_Secants]) -> Optional[Vec]:
    """The common line of two sides that run opposite ways, more nearly so the shorter the step."""
    sines: List[float] = []
    for pair in secants:
        before, after = unit_vector(pair.before), unit_vector(pair.after)
        if before is None or after is None or _dot(before, after) >= 0.0:
            return None
        sines.append(abs(_cross(before, after)))
        if len(sines) == 1:
            direction = unit_vector((after[0] - before[0], after[1] - before[1]))
    return direction if sines[0] < sines[1] < sines[2] else None


def _is_steady(values: List[float], factor: float) -> bool:
    """Whether the values are positive and within this factor of each other."""
    return min(values) > 0.0 and max(values) <= factor * min(values)


def _dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _cross(a: Vec, b: Vec) -> float:
    return a[0] * b[1] - a[1] * b[0]
