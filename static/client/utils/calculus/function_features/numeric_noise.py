"""Rounding noise: how close values count as equal and where a function is continuous."""

from __future__ import annotations

import math
from typing import Callable

EPS = 2.220446049250313e-16
# Rounding noise of values that underflow: subnormal numbers are spaced 5e-324 apart, so
# their relative precision is far worse than EPS (exp(-x^2) near x = 27 is a staircase)
UNDERFLOW_NOISE = 4.0 * 5e-324
# An extremum value within this fraction of its bump depth counts as zero (touching root)
ZERO_EXTREMUM_RATIO = 1e-9
# Differences below this multiple of the rounding error of the values are flat
FLAT_NOISE_FACTOR = 16.0
# Results closer than this fraction of the interval width (or this many units in the last
# place of x) are one result
_MERGE_DISTANCE = 1e-7
_MERGE_ULPS = 64.0
# A second difference within this many rounding units of its terms counts as zero curvature
CURVATURE_NOISE_FACTOR = 64.0
# Step of the numeric second derivative as a fraction of the sample spacing (first refinement),
# and the further fraction of that step used to polish the answer
CURVATURE_STEP_FRACTION = 0.125
# Measured noise: second differences of 2 * NOISE_PROBE_POINTS + 1 points this fraction of
# the step apart; a curvature (or an unresolved stretch) must exceed it this many times
_NOISE_PROBE_FRACTION = 1.0 / 1024.0
NOISE_PROBE_POINTS = 3
NOISE_MARGIN = 4.0
# Continuity check across an inflection: the change of f over a tiny offset (relative to
# max(1, |x|)) must be at most this fraction of its change over a nearby offset
_CONTINUITY_OFFSET = 1e-9
_CONTINUITY_RATIO = 0.1
# ...and at most this fraction of the nearby offset, which a large |x| would otherwise exceed
_CONTINUITY_NEAR_FRACTION = 1e-3
# The same check beside an extremum, with a smaller tiny offset so that cusps pass
_EXTREMUM_CONTINUITY_FRACTION = 1e-4


def is_continuous_beside(evaluate: Callable[[float], float], x: float, fx: float, near: float) -> bool:
    """On each side, the change of f from x shrinks with the offset (rules out x beside a pole).

    At a large |x| the float next to a pole is the largest value on its side, so no
    neighbour beats it; but its change over one float is as large as over a wider offset.
    Smooth extrema, kinks and cusps such as |x|^(1/3) change far less over the tiny offset.
    """
    tiny = max(_EXTREMUM_CONTINUITY_FRACTION * near, 0.75 * EPS * abs(x))
    for side in (-1.0, 1.0):
        tiny_value, near_value = evaluate(x + side * tiny), evaluate(x + side * near)
        if not (math.isfinite(tiny_value) and math.isfinite(near_value)):
            return False
        noise = CURVATURE_NOISE_FACTOR * (EPS * max(abs(fx), abs(tiny_value), abs(near_value)) + UNDERFLOW_NOISE)
        if abs(tiny_value - fx) > _CONTINUITY_RATIO * abs(near_value - fx) + noise:
            return False
    return True


def changes_sign(before: float, after: float) -> bool:
    """Both values are finite and non-zero, with opposite signs."""
    if not (math.isfinite(before) and math.isfinite(after)) or before == 0.0 or after == 0.0:
        return False
    return (before < 0.0) != (after < 0.0)


def measured_noise(evaluate: Callable[[float], float], x: float, spacing: float) -> float:
    """The largest second difference of f among points spaced 1/1024 of the spacing around x.

    So close together a resolved curve contributes about a millionth of its second
    differences at the spacing, so this measures the rounding noise of f there (random
    noise, at least; a staircase of rounded values can look straight at these offsets).
    """
    offset = spacing * _NOISE_PROBE_FRACTION
    values = [evaluate(x + k * offset) for k in range(-NOISE_PROBE_POINTS, NOISE_PROBE_POINTS + 1)]
    noise = 0.0
    for k in range(1, len(values) - 1):
        difference = values[k - 1] - 2.0 * values[k] + values[k + 1]
        if math.isfinite(difference):
            noise = max(noise, abs(difference))
    return noise


def is_continuous_at(evaluate: Callable[[float], float], x: float, spacing: float) -> bool:
    """The change of f across x shrinks as the offset shrinks (rules out jumps and poles).

    Scale-free, so steep but continuous points (cbrt at 0) pass: a jump keeps its size
    and a pole grows, while a continuous function's change tends to zero.
    """
    near = CURVATURE_STEP_FRACTION * spacing
    # Far below the near offset (at |x| = 1e6 a relative 1e-9 is already half of it), yet a
    # few units of x's last place, so that x -/+ tiny are distinct numbers
    tiny = max(min(_CONTINUITY_OFFSET * max(1.0, abs(x)), _CONTINUITY_NEAR_FRACTION * near), 4.0 * EPS * abs(x))
    values = (evaluate(x - tiny), evaluate(x + tiny), evaluate(x - near), evaluate(x + near))
    if not all(math.isfinite(value) for value in values):
        return False
    left_value, right_value, near_left, near_right = values
    noise = CURVATURE_NOISE_FACTOR * (EPS * max(abs(value) for value in values) + UNDERFLOW_NOISE)
    return abs(right_value - left_value) <= _CONTINUITY_RATIO * abs(near_right - near_left) + noise


def is_near(x1: float, x2: float, span: float, slack: float = 0.0) -> bool:
    """Closer than the sampling can tell apart, a few units in the last place of x, or ``slack``.

    Not a fraction of |x|: at x = 1e8 that would be wider than the features to tell apart.
    """
    ulps = _MERGE_ULPS * EPS * max(abs(x1), abs(x2))
    return abs(x1 - x2) <= max(_MERGE_DISTANCE * span, ulps, slack)
