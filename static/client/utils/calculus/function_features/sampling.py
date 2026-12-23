"""Samples of a function on an interval: how many, split at breakpoints, refined where unresolved."""

from __future__ import annotations

import math
from typing import Callable, Iterable, List, Optional, Tuple

from utils.calculus.function_features.feature_types import Piece
from utils.calculus.function_features.numeric_noise import (
    CURVATURE_NOISE_FACTOR,
    CURVATURE_STEP_FRACTION,
    EPS,
    NOISE_MARGIN,
    NOISE_PROBE_POINTS,
    UNDERFLOW_NOISE,
    is_continuous_beside,
    measured_noise,
)

# Sample counts: at least MIN_SAMPLES, SAMPLES_PER_UNIT per unit of x, SAMPLES_PER_PIXEL
# per screen pixel and SAMPLES_PER_PERIOD per period, capped at MAX_SAMPLES (Brython
# evaluates every sample through the Python expression evaluator).
MIN_SAMPLES = 500
MAX_SAMPLES = 10000
SAMPLES_PER_UNIT = 25
SAMPLES_PER_PIXEL = 2
SAMPLES_PER_PERIOD = 40
MIN_SEGMENT_SAMPLES = 16

# Local refinement: where the samples do not resolve the curve, each sample step is split
# into _REFINE_FACTOR steps, at most _REFINE_DEPTH times over, spending at most
# _REFINE_BUDGET extra evaluations per sample taken
_REFINE_FACTOR = 8
_REFINE_DEPTH = 3
_REFINE_BUDGET = 1.0
# The curve is unresolved where the fourth difference of the samples is above this fraction
# of their second differences: the curvature changes within about two sample steps
_UNRESOLVED_RATIO = 0.5
# Steps refined either side of an unresolved stretch, and steps left alone next to a
# breakpoint (the curve is steep next to a vertical asymptote, not unresolved)
_REFINE_MARGIN = 1
_BREAKPOINT_SKIP = 4
# Steps are not refined below this many units in the last place of x
_REFINE_MIN_ULPS = 64.0

# Breakpoints are approached no closer than this fraction of the interval width
_BREAKPOINT_GAP = 1e-9


def sample_count(span: float, pixel_span: Optional[float] = None, period: Optional[float] = None) -> int:
    """Return how many samples to take over an interval of width ``span``.

    ``pixel_span`` is the interval's width on screen (from the canvas) and ``period`` the
    function's period when it is periodic; both raise the count so no visible wiggle or
    period is skipped.
    """
    count = max(MIN_SAMPLES, math.ceil(span * SAMPLES_PER_UNIT))
    if pixel_span is not None and math.isfinite(pixel_span) and pixel_span > 0:
        count = max(count, math.ceil(pixel_span * SAMPLES_PER_PIXEL))
    if period is not None and math.isfinite(period) and period > 0:
        count = max(count, math.ceil(span / period * SAMPLES_PER_PERIOD))
    return int(min(count, MAX_SAMPLES))


def checked_interval(left: float, right: float) -> Tuple[float, float]:
    left, right = float(left), float(right)
    if not (math.isfinite(left) and math.isfinite(right)):
        raise ValueError("The interval bounds must be finite numbers.")
    if left >= right:
        raise ValueError(f"The left bound ({left}) must be less than the right bound ({right}).")
    return left, right


def safe_evaluator(f: Callable[[float], float]) -> Callable[[float], float]:
    """Wrap f so that every failure or non-real value comes back as NaN."""

    def evaluate(x: float) -> float:
        try:
            value = f(x)
        except Exception:
            return math.nan
        if isinstance(value, complex):
            if value.imag != 0:
                return math.nan
            value = value.real
        try:
            return float(value)
        except Exception:
            return math.nan

    return evaluate


def _segments(left: float, right: float, breakpoints: Iterable[float]) -> List[Tuple[float, float]]:
    """Split [left, right] at the breakpoints inside it, keeping a small gap around each."""
    gap = _BREAKPOINT_GAP * (right - left)
    cuts = sorted({float(b) for b in breakpoints if math.isfinite(float(b)) and left < float(b) < right})
    pieces: List[Tuple[float, float]] = []
    start = left
    for cut in cuts:
        if cut - gap > start:
            pieces.append((start, cut - gap))
        start = cut + gap
    if right > start:
        pieces.append((start, right))
    return pieces


def sampled_segments(
    evaluate: Callable[[float], float],
    left: float,
    right: float,
    breakpoints: Iterable[float],
    total_samples: int,
) -> List[Piece]:
    """Each continuous piece of [left, right] with its sample grid and values.

    The grid is uniform, plus finer samples where it does not resolve the curve.
    """
    span = right - left
    cuts = _discontinuities(evaluate, breakpoints, span / max(1, total_samples))
    inner_cuts = sorted(cut for cut in cuts if left < cut < right)
    pieces: List[Piece] = []
    for a, b in _segments(left, right, cuts):
        count = max(MIN_SEGMENT_SAMPLES, int(round(total_samples * (b - a) / span)))
        xs = [a + (b - a) * i / count for i in range(count)] + [b]
        ys = [evaluate(x) for x in xs]
        budget = int(_REFINE_BUDGET * count)
        xs, ys = _refined_samples(evaluate, xs, ys, budget, a != left, b != right)
        cut_after = next((cut for cut in inner_cuts if cut >= b), None) if b != right else None
        pieces.append(Piece(a, b, xs, ys, (b - a) / count, cut_after))
    return pieces


def _discontinuities(evaluate: Callable[[float], float], breakpoints: Iterable[float], step: float) -> List[float]:
    """The breakpoints where f really is discontinuous: undefined, a pole, a jump or a hole.

    A breakpoint where f is defined and continuous (the corner where two pieces of a
    piecewise function meet) is sampled through like any other point, so a root or an
    extremum right there (|x| with a breakpoint at 0) is not lost in the gap around a cut.
    """
    near = CURVATURE_STEP_FRACTION * step
    cuts: List[float] = []
    for breakpoint in breakpoints:
        x = float(breakpoint)
        value = evaluate(x)
        if not (math.isfinite(value) and is_continuous_beside(evaluate, x, value, near)):
            cuts.append(x)
    return cuts


def _refined_samples(
    evaluate: Callable[[float], float],
    xs: List[float],
    ys: List[float],
    budget: int,
    cut_before: bool,
    cut_after: bool,
) -> Tuple[List[float], List[float]]:
    """Add finer samples where the uniform grid does not resolve the curve.

    Stretches whose curvature changes within about two steps (close or steep features)
    are resampled with steps _REFINE_FACTOR times finer, and so on _REFINE_DEPTH times,
    worst stretches first, until the evaluation budget is spent. Features are then found
    on the merged grid by the same tests as everywhere else.
    """
    added: List[Tuple[float, float]] = []
    grids = [(xs, ys, cut_before, cut_after)]
    for _ in range(_REFINE_DEPTH):
        # (severity, grid xs, grid ys, starts at a breakpoint, ends at a breakpoint)
        stretches: List[Tuple[float, List[float], List[float], bool, bool]] = []
        for grid_xs, grid_ys, before, after in grids:
            for first, last, severity in _unresolved_stretches(grid_ys, before, after):
                stretches.append(
                    (
                        severity,
                        grid_xs[first : last + 1],
                        grid_ys[first : last + 1],
                        before and first == 0,
                        after and last == len(grid_xs) - 1,
                    )
                )
        stretches.sort(key=lambda stretch: (-stretch[0], stretch[1][0]))
        grids = []
        for _, coarse_xs, coarse_ys, before, after in stretches:
            cost = (len(coarse_xs) - 1) * (_REFINE_FACTOR - 1)
            fine_step = (coarse_xs[1] - coarse_xs[0]) / _REFINE_FACTOR
            if cost > budget or fine_step <= _REFINE_MIN_ULPS * EPS * max(abs(coarse_xs[0]), abs(coarse_xs[-1])):
                continue
            budget -= 2 * NOISE_PROBE_POINTS + 1
            if _is_noise(evaluate, coarse_xs, coarse_ys):
                continue
            budget -= cost
            fine_xs, fine_ys = _subdivided(evaluate, coarse_xs, coarse_ys)
            added.extend((x, y) for k, (x, y) in enumerate(zip(fine_xs, fine_ys)) if k % _REFINE_FACTOR)
            grids.append((fine_xs, fine_ys, before, after))
        if not grids:
            break
    if not added:
        return xs, ys
    merged = dict(zip(xs, ys))
    for x, y in added:
        merged.setdefault(x, y)
    ordered = sorted(merged)
    return ordered, [merged[x] for x in ordered]


def _is_noise(evaluate: Callable[[float], float], xs: List[float], ys: List[float]) -> bool:
    """The second differences of an unresolved stretch are no larger than f's measured noise.

    Noise looks unresolved at every step (its fourth differences are as large as its second
    ones); refining it would only multiply the sign changes it makes.
    """
    scale = 0.0
    for i in range(1, len(ys) - 1):
        second = ys[i - 1] - 2.0 * ys[i] + ys[i + 1]
        if math.isfinite(second):
            scale = max(scale, abs(second))
    middle = len(xs) // 2
    return scale <= NOISE_MARGIN * measured_noise(evaluate, xs[middle], xs[middle + 1] - xs[middle])


def _subdivided(
    evaluate: Callable[[float], float], xs: List[float], ys: List[float]
) -> Tuple[List[float], List[float]]:
    """Split every step of the grid into _REFINE_FACTOR equal steps, keeping the known samples."""
    fine_xs: List[float] = [xs[0]]
    fine_ys: List[float] = [ys[0]]
    for i in range(len(xs) - 1):
        a, b = xs[i], xs[i + 1]
        for k in range(1, _REFINE_FACTOR):
            x = a + (b - a) * k / _REFINE_FACTOR
            fine_xs.append(x)
            fine_ys.append(evaluate(x))
        fine_xs.append(b)
        fine_ys.append(ys[i + 1])
    return fine_xs, fine_ys


def _unresolved_stretches(ys: List[float], cut_before: bool, cut_after: bool) -> List[Tuple[int, int, float]]:
    """Sample index ranges (first, last, severity) of a uniform grid that the samples do not resolve.

    There the fourth difference is comparable to the second differences around it (the
    curvature changes within about two steps), the second differences being above rounding
    noise. Steps next to a breakpoint are left alone, as are undefined samples.
    """
    count = len(ys)
    low = _BREAKPOINT_SKIP if cut_before else 2
    high = count - 1 - (_BREAKPOINT_SKIP if cut_after else 2)
    # seconds[i] and noise[i] belong to sample i + 1; an undefined sample makes its seconds non-finite
    seconds = [ys[i] - 2.0 * ys[i + 1] + ys[i + 2] for i in range(count - 2)]
    sizes = [abs(y) for y in ys]
    noise = [
        CURVATURE_NOISE_FACTOR * (EPS * (sizes[i] + 2.0 * sizes[i + 1] + sizes[i + 2]) + UNDERFLOW_NOISE)
        for i in range(count - 2)
    ]
    flagged: List[Tuple[int, float]] = []
    for i in range(low, high):
        s0, s1, s2 = seconds[i - 2], seconds[i - 1], seconds[i]
        fourth = s0 - 2.0 * s1 + s2
        scale = max(abs(s0), abs(s1), abs(s2))
        # Cheap test first: almost every sample of a resolved curve fails it
        if not abs(fourth) > _UNRESOLVED_RATIO * scale or not math.isfinite(fourth):
            continue
        if scale <= max(noise[i - 2], noise[i - 1], noise[i]):
            continue
        flagged.append((i, abs(fourth) / scale))
    stretches: List[Tuple[int, int, float]] = []
    for i, severity in flagged:
        first = max(0, i - 1 - _REFINE_MARGIN)
        last = min(count - 1, i + 1 + _REFINE_MARGIN)
        if stretches and first <= stretches[-1][1]:
            previous = stretches[-1]
            stretches[-1] = (previous[0], last, max(previous[2], severity))
        else:
            stretches.append((first, last, severity))
    return stretches
