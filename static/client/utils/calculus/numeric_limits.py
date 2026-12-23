"""Numeric limits: where a function settles as x grows and what a run of samples converges to."""

from __future__ import annotations

import math
from typing import Callable, List, Optional

from utils.calculus.pole_probes import probe_side_verdict

# f is sampled at x = sign * 9.73 * 4^k for k < 12 (9.73 to 4.1e7). The start is not an
# integer, so integer-periodic parts such as x - floor(x) are not sampled in phase; the
# first four samples come before exp() overflows (x = 709.8), so quotients that become
# inf/inf there, such as cosh(x)/sinh(x), keep four; and the largest x keeps x^2 below
# 2^53, so cancellations such as sqrt(x^2 + x) - x stay exact enough.
_INFINITY_PROBE_START = 9.73
_INFINITY_PROBE_FACTOR = 4.0
_INFINITY_PROBE_COUNT = 12
# Convergence and Aitken extrapolation are judged on the trailing samples, so an offset or
# a scale that keeps the first samples far from the limit ((x+500)/(x-500), atan(x/1000))
# does not hide it.
_SETTLED_TAIL = 5
# Settled samples: the last four span at most 1e-4 * max(1, |value|) and at most a quarter
# of the four before them (so a bounded oscillation such as 1 + 1e-5*sin(x) does not settle).
_SETTLED_WINDOW = 4
_SETTLED_SPREAD = 1e-4
_SETTLED_SHRINK = 4.0
# Two successive Aitken extrapolations must agree to this relative tolerance.
_AITKEN_AGREEMENT = 1e-6
# A settled value is never trusted beyond 12 significant digits.
_SETTLED_PRECISION = 1e-12
# Bisections from the last finite sample towards an infinite one (a gap 2^-40 of the first).
_OVERFLOW_BISECTIONS = 40


def limit_at_infinity(evaluate: Callable[[float], Optional[float]], sign: float) -> Optional[float]:
    """Estimate lim f(x) as x -> sign * infinity from samples; None if f does not settle on a finite value.

    evaluate must use IEEE arithmetic (mathjs_probe_evaluator), so an overflow inside f
    carries through it: 1/(1 + exp(-x)) is 0 where exp(-x) overflows. f undefined at a
    sample (not real) means no limit on that side. An infinite sample or a NaN one (inf/inf,
    e.g. cosh(x)/sinh(x) once both overflow) ends the sampling, and the samples before it
    are judged. After an infinite sample, f just before the overflow (_value_before_overflow)
    must also be at least as close to the limit as the last sample: exp(x-700) + 1 reads 1
    up to x = 622.7 but nears 1e308 before it overflows, so it has no limit. That value is
    a check, not a sample: it lies off the 4-fold grid, which Aitken extrapolation needs.
    """
    values: List[float] = []
    previous_x = 0.0
    before_overflow: Optional[float] = None
    for index in range(_INFINITY_PROBE_COUNT):
        x = sign * _INFINITY_PROBE_START * _INFINITY_PROBE_FACTOR**index
        value = evaluate(x)
        if value is None:
            return None
        if math.isnan(value):
            break
        if math.isinf(value):
            if not values:
                return None
            before_overflow = _value_before_overflow(evaluate, previous_x, x)
            if before_overflow is None:
                return None
            break
        values.append(value)
        previous_x = x
    limit = settled_value(values)
    if limit is None or before_overflow is None:
        return limit
    slack = _SETTLED_SPREAD * max(1.0, abs(limit))
    if abs(before_overflow - limit) > abs(values[-1] - limit) + slack:
        return None
    return limit


def _value_before_overflow(
    evaluate: Callable[[float], Optional[float]], finite_x: float, infinite_x: float
) -> Optional[float]:
    """f just before it stops being finite between finite_x and infinite_x; None where f is not real.

    An infinite f is either f itself overflowing, where f is huge just before (exp(x-700) + 1
    nears 1e308), or an overflow inside f that a later operation keeps infinite although f
    stays finite (log(1 + exp(x)) - x is log(inf) - x = inf, yet about 0 just before).
    """
    best = evaluate(finite_x)
    low, high = finite_x, infinite_x
    for _ in range(_OVERFLOW_BISECTIONS):
        middle = (low + high) / 2
        value = evaluate(middle)
        if value is None:
            return None
        if math.isfinite(value):
            best, low = value, middle
        else:
            high = middle
    return best


def aitken(first: float, second: float, third: float) -> Optional[float]:
    """Aitken's delta-squared extrapolation of three successive samples; None if undefined."""
    later = third - second
    if later == 0:
        return third
    denominator = later - (second - first)
    if denominator == 0:
        return None
    return third - later * later / denominator


def settled_value(values: List[float]) -> Optional[float]:
    """The finite value samples (nearest last) settle on, rounded to the precision they support.

    When the trailing samples converge (probe_side_verdict on the last
    _SETTLED_TAIL), they are extrapolated with Aitken's delta-squared process, accepted
    when the last two extrapolations agree. Otherwise the samples settle if the last four
    barely spread and spread much less than the four before them (float noise near the
    limit, decaying oscillations such as sin(x)/x). The value is rounded to the digits its
    tolerance supports, so 1/x gives 0 and floor(x)/x gives 1.
    """
    if len(values) < 4 or not all(math.isfinite(value) for value in values):
        return None
    estimate: Optional[float] = None
    tolerance = 0.0
    # Slices start at max(0, ...): Brython returns only the last item for values[-5:] when
    # values has fewer than five items.
    tail = values[max(0, len(values) - _SETTLED_TAIL) :]
    if probe_side_verdict(tail) == "converge":
        previous = aitken(values[-4], values[-3], values[-2])
        latest = aitken(values[-3], values[-2], values[-1])
        if previous is not None and latest is not None and math.isfinite(previous) and math.isfinite(latest):
            if abs(latest - previous) <= _AITKEN_AGREEMENT * max(1.0, abs(latest)):
                estimate, tolerance = latest, abs(latest - previous)
    if estimate is None:
        window = _SETTLED_WINDOW
        last = values[len(values) - window :]
        earlier = values[max(0, len(values) - 2 * window) : len(values) - window]
        spread_last = max(last) - min(last)
        middle = sorted(last)[len(last) // 2]
        if spread_last > _SETTLED_SPREAD * max(1.0, abs(middle)):
            return None
        if spread_last > 0:
            if not earlier or spread_last * _SETTLED_SHRINK > max(earlier) - min(earlier):
                return None
        estimate, tolerance = values[-1], spread_last
    tolerance = max(tolerance, _SETTLED_PRECISION * max(1.0, abs(estimate)))
    digits = min(12, max(0, int(math.floor(-math.log10(tolerance)))))
    rounded = round(estimate, digits)
    return 0.0 if rounded == 0 else float(rounded)
