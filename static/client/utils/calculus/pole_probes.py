"""Whether a function grows without bound beside a point, from samples on each side of it."""

from __future__ import annotations

import bisect
import math
from typing import Callable, List, Optional, Tuple


def _same_point(a: float, b: float) -> bool:
    """True when a and b are closer than _PROBE_SAME_POINT relative to max(1, |a|, |b|)."""
    return abs(a - b) <= _PROBE_SAME_POINT * max(1.0, abs(a), abs(b))


def merge_close_points(points: List[float]) -> List[float]:
    """Sorted points with near-duplicates merged, keeping the one nearest zero (0 over 1.4e-9).

    One sort and one pass: a point joins the run of its predecessor when the two are the
    same point (_same_point), so a run of close points collapses to one.
    """
    merged: List[float] = []
    previous: Optional[float] = None
    for point in sorted(points):
        if previous is not None and _same_point(point, previous):
            if abs(point) < abs(merged[-1]):
                merged[-1] = point
        else:
            merged.append(point)
        previous = point
    return merged


def nearest_other_distance(sorted_points: List[float], x0: float, include_same: bool = False) -> float:
    """Distance from x0 to the nearest point of sorted_points that is not x0 itself.

    Points within _PROBE_SAME_POINT of x0 count as x0 and are skipped, unless include_same,
    in which case finding one returns 0.0. Returns inf when there is no other point.
    """
    index = bisect.bisect_left(sorted_points, x0)
    nearest = math.inf
    # Merged points are never the same point as each other, so at most one neighbour on
    # each side can be x0 itself; two on each side are enough.
    for neighbour in sorted_points[max(0, index - 2) : index + 2]:
        if _same_point(neighbour, x0):
            if include_same:
                return 0.0
            continue
        nearest = min(nearest, abs(neighbour - x0))
    return nearest


def classify_poles(
    evaluate: Optional[Callable[[float], Optional[float]]],
    poles: List[float],
    singular_points: List[float],
) -> Tuple[List[float], List[float]]:
    """Split denominator zeros or tan() poles into (asymptotes, point discontinuities) by
    sampling f beside each one (the quick verdict, else the full classifier).

    A pole where f stays bounded is not an asymptote: (x^2-1)/(x-1) at 1, x/tan(x) and
    1/tan(x) at pi/2, and tan(x)*(x - 101*pi/2) at 101*pi/2 only.
    """
    if evaluate is None or not poles:
        return list(poles), []
    asymptotes: List[float] = []
    holes: List[float] = []
    for pole in poles:
        verdict = _quick_pole_verdict(evaluate, pole, _probe_start(pole, singular_points))
        if verdict is None:
            verdict = _is_asymptote_at_denominator_zero(evaluate, pole, singular_points)
        (asymptotes if verdict else holes).append(pole)
    return asymptotes, holes


# Quick verdict before the full classifier, which costs up to 56 evaluations per point
# (thousands of tan() poles made that seconds in Brython). f is sampled at x0 +/- start/8^k
# for k = 0, 1, 2 on a side and judged on the two differences, so adding a constant to f
# changes nothing: the second at least _STEEP_GROWTH times the first, same sign, is growth
# (a simple pole gives 8); at most _QUICK_SHRINK times the first on both sides is a
# bounded, converging f (x/tan(x) gives 1/8, tan(x)*(x - x0) 1/64). Anything else, or an
# undefined or infinite sample, goes to the full classifier.
_STEEP_GROWTH = 4.0
_QUICK_SHRINK = 0.25


def _quick_pole_verdict(evaluate: Callable[[float], Optional[float]], x0: float, start: float) -> Optional[bool]:
    """True (asymptote), False (point discontinuity) or None (not clear: use the full classifier)."""
    # written out without generators or casts: it runs for each of thousands of tan() poles
    steep, shrink, isfinite = _STEEP_GROWTH, _QUICK_SHRINK, math.isfinite
    converging_sides = 0
    for offset in (start, -start):
        far = evaluate(x0 + offset)
        middle = evaluate(x0 + offset / 8.0)
        near = evaluate(x0 + offset / 64.0)
        if far is None or middle is None or near is None:
            return None
        if not (isfinite(far) and isfinite(middle) and isfinite(near)):
            return None
        first, second = middle - far, near - middle
        if first != 0 and (first > 0) == (second > 0) and abs(second) >= steep * abs(first):
            return True
        if abs(second) <= shrink * abs(first):
            converging_sides += 1
    return False if converging_sides == 2 else None


def _probe_start(x0: float, singular_points: List[float]) -> float:
    """The first sampling offset beside x0: 1e-2 * max(1, |x0|), or a tenth of the distance to the nearest other singular point."""
    scale = max(1.0, abs(x0))
    return min(PROBE_START * scale, nearest_other_distance(singular_points, x0) / 10)


# Sampling beside a denominator zero x0: the first offset is 1e-2 * max(1, |x0|), or a tenth
# of the distance to the nearest other singular point if smaller (points closer than
# 1e-6 * max(1, |x0|) count as x0 itself); each next offset is 4 times smaller.
PROBE_START = 1e-2
_PROBE_FACTOR = 4.0
_PROBE_COUNT = 7
_PROBE_SAME_POINT = 1e-6
# A sample is float noise (cancellation) when moving x by up to 3e-6 of its offset changes f
# by more than a tenth of the step from the previous sample; sampling stops before it.
_PROBE_JITTER = 1e-6
_PROBE_NOISE = 0.1
# Successive differences shrinking to at most 0.9 of the previous one converge.
_PROBE_SHRINK = 0.9
# Log-like growth: ratios of successive differences rising by >= 0.005 each, to >= 0.7.
_PROBE_SLOW_GROWTH_RATIO = 0.7
_PROBE_SLOW_GROWTH_STEP = 0.005
# Unbounded oscillation: the last two |f| exceed the first two by this factor.
_PROBE_ENVELOPE = 100.0


def _is_asymptote_at_denominator_zero(
    evaluate: Callable[[float], Optional[float]], x0: float, singular_points: List[float]
) -> bool:
    """True if the denominator zero x0 is a vertical asymptote, False for a point discontinuity.

    Each side is sampled at shrinking offsets and judged on the differences between
    successive samples, never on |f| relative to its own value, so adding a constant to
    f changes nothing. x0 is an asymptote if f grows on either side, or if f is undefined
    on both sides; otherwise (f converges, or stays bounded without converging, as
    sin(1/x) does at 0) it is a point discontinuity.
    """
    start = _probe_start(x0, singular_points)
    verdicts = [probe_side_verdict(probe_side(evaluate, x0, side, start)) for side in (-1.0, 1.0)]
    return "grow" in verdicts or verdicts == ["undefined", "undefined"]


def probe_side(
    evaluate: Callable[[float], Optional[float]], x0: float, side: float, start: float
) -> Optional[List[float]]:
    """Samples of f on one side of x0, nearest last; None if f is undefined there.

    Sampling stops at an infinite value (kept) or before a sample dominated by float noise.
    """
    values: List[float] = []
    for index in range(_PROBE_COUNT):
        offset = start / _PROBE_FACTOR**index
        value = evaluate(x0 + side * offset)
        if value is None:
            return None
        if math.isinf(value):
            values.append(value)
            break
        if values:
            step = abs(value - values[-1])
            jittered = [evaluate(x0 + side * offset * (1 + j * _PROBE_JITTER)) for j in (1, 2, 3)]
            if any(
                other is None or math.isinf(other) or abs(other - value) > _PROBE_NOISE * step for other in jittered
            ):
                break
        values.append(value)
    return values


def probe_side_verdict(values: Optional[List[float]]) -> str:
    """Classify one side's samples as "grow", "converge", "neither" or "undefined".

    - grow: an infinite sample; or differences that do not shrink (each at least 0.9 of
      the one before) while f moves one way or |f| keeps rising (powers of any positive
      exponent, even 1/x^0.004, logs, sin(1/x)/x); or ratios of differences rising towards
      1 (log(log(1/x))); or, failing convergence, |f| rising 100-fold over the samples.
    - converge: every difference at most 0.9 of the one before (holes, jumps, and slow
      limits such as |x|^0.25). Edge: a limit approached like L + c*|h|^p with p below
      about 0.076 shrinks by less than 0.9 per 4-fold step and is read as growth.
    - neither: bounded without converging (sin(1/x)), or fewer than three clean samples.
    """
    if values is None:
        return "undefined"
    if any(math.isinf(value) for value in values):
        return "grow"
    if len(values) < 3:
        return "neither"
    differences = [later - earlier for earlier, later in zip(values, values[1:])]
    ratios = [
        (0.0 if later == 0 else float("inf")) if earlier == 0 else abs(later) / abs(earlier)
        for earlier, later in zip(differences, differences[1:])
    ]
    one_way = all(d > 0 for d in differences) or all(d < 0 for d in differences)
    rising = all(abs(later) > abs(earlier) for earlier, later in zip(values, values[1:]))
    if (one_way or rising) and all(ratio >= _PROBE_SHRINK for ratio in ratios):
        return "grow"
    if (
        one_way
        and len(ratios) >= 2
        and ratios[-1] >= _PROBE_SLOW_GROWTH_RATIO
        and all(later - earlier >= _PROBE_SLOW_GROWTH_STEP for earlier, later in zip(ratios, ratios[1:]))
    ):
        return "grow"
    if all(ratio <= _PROBE_SHRINK for ratio in ratios):
        return "converge"
    first = max(abs(value) for value in values[:2])
    if max(abs(value) for value in values[-2:]) > _PROBE_ENVELOPE * first:
        return "grow"
    return "neither"
