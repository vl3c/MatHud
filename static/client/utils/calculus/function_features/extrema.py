"""Local minima and maxima of the sampled pieces."""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Tuple

from utils.calculus.function_features.brent import GOLDEN, SQRT_EPS, brent_minimize
from utils.calculus.function_features.feature_types import KIND_LOCAL_MAX, KIND_LOCAL_MIN, Extremum
from utils.calculus.function_features.numeric_noise import (
    CURVATURE_STEP_FRACTION,
    EPS,
    FLAT_NOISE_FACTOR,
    UNDERFLOW_NOISE,
    ZERO_EXTREMUM_RATIO,
    is_continuous_beside,
)

# A refined extremum may move past the best sample by at most this many bump depths
_EXTREMUM_RUNAWAY_FACTOR = 10.0
# An extremum must have no clearly better value at these fractions of its flatness radius
# (better by more than noise and this fraction of its bump depth)
_NEIGHBOUR_DEPTH_RATIO = 1e-3
_NEIGHBOUR_FRACTIONS = (0.25, 0.0625)


def find_segment_extrema(
    evaluate: Callable[[float], float], xs: List[float], ys: List[float], span: float, flat_limit: float
) -> List[Extremum]:
    """Bracket slope sign changes between samples and refine each with Brent's minimizer.

    Sign changes more than ``flat_limit`` apart are the ends of a plateau, not an extremum.
    """
    extrema: List[Extremum] = []
    last_sign = 0
    last_index = -1
    for i in range(len(xs) - 1):
        sign = _slope_sign(ys[i], ys[i + 1])
        if sign is None:
            last_sign, last_index = 0, -1
            continue
        if sign == 0:
            continue
        if last_sign == -sign and xs[i] - xs[last_index] <= flat_limit:
            kind = KIND_LOCAL_MAX if last_sign > 0 else KIND_LOCAL_MIN
            extremum = _refine_extremum(evaluate, xs, ys, last_index, i + 1, kind, span)
            if extremum is not None:
                extrema.append(extremum)
        last_sign, last_index = sign, i
    return extrema


def _slope_sign(ya: float, yb: float) -> Optional[int]:
    """+1 rising, -1 falling, 0 flat within rounding noise, None where f is undefined."""
    if not (math.isfinite(ya) and math.isfinite(yb)):
        return None
    difference = yb - ya
    if abs(difference) <= FLAT_NOISE_FACTOR * (EPS * max(abs(ya), abs(yb)) + UNDERFLOW_NOISE):
        return 0
    return 1 if difference > 0 else -1


def _refine_extremum(
    evaluate: Callable[[float], float],
    xs: List[float],
    ys: List[float],
    first: int,
    last: int,
    kind: str,
    span: float,
) -> Optional[Extremum]:
    """Refine the extremum between samples ``first`` and ``last``; None if it runs off to a pole."""
    direction = 1.0 if kind == KIND_LOCAL_MIN else -1.0

    def objective(x: float) -> float:
        value = evaluate(x)
        return direction * value if math.isfinite(value) else math.inf

    inner = ys[first + 1 : last]
    best_sample = min(inner) if kind == KIND_LOCAL_MIN else max(inner)
    depth = max(abs(ys[first] - best_sample), abs(ys[last] - best_sample))
    low, high = xs[first], xs[last]
    x, scaled = brent_minimize(objective, low, high, xatol=EPS * span)
    x, scaled = _polish_minimum(objective, x, scaled, low, high)
    if not math.isfinite(scaled) or scaled > direction * best_sample:
        # Never report a point worse than the best sample
        best_index = first + 1 + inner.index(best_sample)
        x, scaled = xs[best_index], direction * best_sample
    y = direction * scaled
    if abs(y - best_sample) > _EXTREMUM_RUNAWAY_FACTOR * depth:
        return None
    radius = _flatness_radius(objective, x, scaled, high - low)
    # How much f changes within the minimizer's resolution of x: large at a cusp
    # (|x|^(2/3) is 4e-12 where x misses 0 by 7e-18), negligible at a smooth extremum
    resolution = 2.0 * (4.0 * EPS * abs(x) + EPS * span)
    blur = 0.0
    for value in (evaluate(x - resolution), evaluate(x + resolution)):
        if math.isfinite(value):
            blur = max(blur, abs(value - y))
    if (
        radius >= high - low
        or _has_better_neighbour(objective, x, scaled, radius, blur, depth)
        or not is_continuous_beside(evaluate, x, y, CURVATURE_STEP_FRACTION * (high - low) / (last - first))
    ):
        # x is beside a pole (a sample close to tan's asymptote), not an extremum
        return None
    return Extremum(x, y, kind, (low, high), depth, radius, max(ZERO_EXTREMUM_RATIO * depth, blur))


def _has_better_neighbour(
    f: Callable[[float], float], x: float, fx: float, radius: float, blur: float, depth: float
) -> bool:
    """f is clearly lower than fx somewhere inside the flatness radius.

    A minimum has no such point, beyond rounding noise and beyond ``blur``, what f changes
    within the minimizer's resolution of x (a cusp such as |x|^(1/3) is 4e-6 where x misses
    0 by 5e-17). Next to a pole the radius ends just past the pole (where f changes sign),
    so a quarter of it is still on the pole's side, where f runs away by a sizeable part of
    the bump depth; rounding noise of f, which can be far above a few eps (exp(-x/2) *
    sin(5*x) near x = 140 rounds sin's argument 700), stays far below that.
    """
    margin = FLAT_NOISE_FACTOR * (EPS * abs(fx) + UNDERFLOW_NOISE) + blur + _NEIGHBOUR_DEPTH_RATIO * depth
    for fraction in _NEIGHBOUR_FRACTIONS:
        if min(f(x - fraction * radius), f(x + fraction * radius)) < fx - margin:
            return True
    return False


def _polish_minimum(
    f: Callable[[float], float], x: float, fx: float, low: float, high: float, max_iter: int = 80
) -> Tuple[float, float]:
    """Golden-section search close around Brent's answer, keeping the best point seen.

    Brent's minimizer stops at sqrt(eps) relative accuracy, which suits smooth extrema
    but leaves a kink such as |x - 0.3| at about 1e-9 above its minimum.
    """
    width = 4.0 * (SQRT_EPS * abs(x) + EPS * (high - low))
    a, b = max(low, x - width), min(high, x + width)
    best_x, best_f = x, fx
    c, d = b - (1.0 - GOLDEN) * (b - a), a + (1.0 - GOLDEN) * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(max_iter):
        for point, value in ((c, fc), (d, fd)):
            if value < best_f:
                best_x, best_f = point, value
        if b - a <= 4.0 * EPS * max(abs(a), abs(b), 1e-300):
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - (1.0 - GOLDEN) * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + (1.0 - GOLDEN) * (b - a)
            fd = f(d)
    return best_x, best_f


def _flatness_radius(f: Callable[[float], float], x: float, fx: float, limit: float) -> float:
    """How far from x the objective stays within rounding noise of its minimum fx.

    Any x in that radius is as good a minimizer as any other (x^4 - 1 is flat to
    double precision for |x| < 1e-4), so it bounds the digits worth reporting.
    """
    noise = FLAT_NOISE_FACTOR * EPS * abs(fx)
    radius = max(4.0 * EPS * abs(x), EPS * limit, 1e-300)
    while radius < limit:
        if min(f(x - radius), f(x + radius)) - fx > noise:
            return radius
        radius *= 2.0
    return limit
