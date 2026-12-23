"""Inflection points: sign changes of the second difference, refined and confirmed."""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Tuple

from utils.calculus.function_features.brent import brent_root
from utils.calculus.function_features.feature_types import MAX_FLAT_STEPS, UNIFORM_STEP_TOLERANCE, Piece
from utils.calculus.function_features.numeric_noise import (
    CURVATURE_NOISE_FACTOR,
    CURVATURE_STEP_FRACTION,
    EPS,
    NOISE_MARGIN,
    UNDERFLOW_NOISE,
    changes_sign,
    is_continuous_at,
    is_near,
)

# Share of that factor charged for rounding x inside f (eps * |x| times the slope); the
# rounding of the stencil's own arguments is avoided by using the steps really taken
_ARGUMENT_NOISE_SHARE = 0.125
# Rounding-noise estimate (in ulps) used only to decide how many digits of x to report:
# deciding whether an inflection exists stays conservative, reporting its digits does not
_ROUNDING_NOISE_FACTOR = 4.0
_CURVATURE_POLISH_FRACTION = 0.125
# The second derivative must change sign this many sample spacings either side of an
# inflection, and this many polishing steps either side of it
_INFLECTION_CHECK_STEPS = 2.0
_LOCAL_CHECK_STEPS = 4.0
# Where f is flat to rounding at that distance, the check is repeated at up to this many
# halvings of the spacing
_CONFIRM_HALVINGS = 6
# Noise beside an inflection: probe points this fraction of the spacing apart (not a power
# of two), centred this many spacings either side
_SIDE_PROBE_FRACTION = 0.3713
_SIDE_PROBE_DISTANCE = 3.0
# A bracket end whose curvature is lost in noise moves out by this fraction of the bracket,
# at most this many times
_BRACKET_WIDENING = 0.125
_BRACKET_WIDENINGS = 4
# Halving the polishing step may move an inflection by at most this fraction of the step
_STEP_STABILITY = 0.25


def scan_inflections(
    evaluate: Callable[[float], float],
    span: float,
    pieces: List[Piece],
) -> List[Tuple[float, float]]:
    """Inflection points (x, uncertainty radius) of every sampled continuous piece, merged and sorted."""
    found: List[Tuple[float, float]] = []
    for piece in pieces:
        found.extend(_segment_inflections(evaluate, piece.xs, piece.ys, span, piece.flat_limit()))
    merged: List[Tuple[float, float]] = []
    for inflection in sorted(found):
        if merged and is_near(merged[-1][0], inflection[0], span, merged[-1][1] + inflection[1]):
            continue
        merged.append(inflection)
    return merged


def _segment_inflections(
    evaluate: Callable[[float], float], xs: List[float], ys: List[float], span: float, flat_limit: float
) -> List[Tuple[float, float]]:
    """Bracket sign changes of the second difference between samples and refine each.

    Where the grid was refined the steps differ, so the second difference is the divided
    one and the refinement works on the finest step around the bracket. Sign changes more
    than ``flat_limit`` apart are separated by a straight stretch, not an inflection.
    """
    inflections: List[Tuple[float, float]] = []
    last_sign = 0
    last_index = -1
    for i in range(1, len(xs) - 1):
        sign = _sample_curvature_sign(xs, ys, i)
        if sign is None:
            last_sign, last_index = 0, -1
            continue
        if sign == 0:
            continue
        if last_sign == -sign and xs[i] - xs[last_index] <= flat_limit:
            # The finest step there, unless the bracket spans many steps of flat curvature
            # (x^5 - x near 0 on a refined grid), where a step that small drowns in noise
            spacing = max(
                min(xs[k + 1] - xs[k] for k in range(last_index - 1, i + 1)),
                (xs[i] - xs[last_index]) / (MAX_FLAT_STEPS + 1),
            )
            inflection = _refine_inflection(evaluate, xs[last_index], xs[i], spacing, span)
            if inflection is not None:
                inflections.append(inflection)
        last_sign, last_index = sign, i
    return inflections


def _sample_curvature_sign(xs: List[float], ys: List[float], i: int) -> Optional[int]:
    """Sign of the second difference of the samples around sample i (weighted where the steps differ)."""
    h1, h2 = xs[i] - xs[i - 1], xs[i + 1] - xs[i]
    if abs(h1 - h2) <= UNIFORM_STEP_TOLERANCE * max(h1, h2):
        # The uniform grid (its steps differ only by the rounding of x)
        return _curvature_sign(ys[i - 1], ys[i], ys[i + 1])
    return _curvature_sign(ys[i - 1], ys[i], ys[i + 1], h1=h1, h2=h2)


def _curvature_sign(
    y0: float,
    y1: float,
    y2: float,
    extra_noise: float = 0.0,
    factor: float = CURVATURE_NOISE_FACTOR,
    h1: float = 1.0,
    h2: float = 1.0,
) -> Optional[int]:
    """Sign of the second difference y0 - 2*y1 + y2: 0 within rounding noise, None if undefined.

    With unequal steps h1 (before y1) and h2 (after) it is the weighted difference
    (2*h2*y0 - 2*(h1 + h2)*y1 + 2*h1*y2) / (h1 + h2), which is the same for equal steps.
    """
    if not (math.isfinite(y0) and math.isfinite(y1) and math.isfinite(y2)):
        return None
    if h1 == h2:
        second = y0 - 2.0 * y1 + y2
        size = abs(y0) + 2.0 * abs(y1) + abs(y2)
    else:
        w0, w2 = 2.0 * h2 / (h1 + h2), 2.0 * h1 / (h1 + h2)
        second = w0 * y0 - 2.0 * y1 + w2 * y2
        size = w0 * abs(y0) + 2.0 * abs(y1) + w2 * abs(y2)
    noise = factor * (EPS * size + UNDERFLOW_NOISE) + extra_noise
    if abs(second) <= noise:
        return 0
    return 1 if second > 0 else -1


def _second_derivative(
    evaluate: Callable[[float], float], step: float, factor: float = CURVATURE_NOISE_FACTOR
) -> Callable[[float], float]:
    """Central-difference second derivative: 0 within rounding noise, NaN where f is undefined.

    The steps are the ones actually taken (x -/+ step rounds to a float), so rounding the
    arguments costs no accuracy. The noise still includes the rounding of x inside f
    (sin(2*x + 1) rounds 2*x + 1: about eps * |x| times the slope), which dominates at large |x|.
    """
    argument_factor = factor * _ARGUMENT_NOISE_SHARE

    def second(x: float) -> float:
        stencil = _stencil(evaluate, x, step)
        if stencil is None:
            return 0.0
        h1, h2, y0, y1, y2 = stencil
        argument_noise = 0.0
        if math.isfinite(y0) and math.isfinite(y2):
            argument_noise = argument_factor * EPS * abs(x) * abs(y2 - y0) / (0.5 * (h1 + h2))
        sign = _curvature_sign(y0, y1, y2, argument_noise, factor, h1, h2)
        if sign is None:
            return math.nan
        if sign == 0:
            return 0.0
        return _divided_second(h1, h2, y0, y1, y2)

    return second


def _stencil(
    evaluate: Callable[[float], float], x: float, step: float
) -> Optional[Tuple[float, float, float, float, float]]:
    """(h1, h2, f(x - h1), f(x), f(x + h2)) with the steps x -/+ step really takes; None below x's precision."""
    before, after = x - step, x + step
    h1, h2 = x - before, after - x
    if h1 <= 0.0 or h2 <= 0.0:
        return None
    return h1, h2, evaluate(before), evaluate(x), evaluate(after)


def _divided_second(h1: float, h2: float, y0: float, y1: float, y2: float) -> float:
    """Second divided difference of samples h1 before and h2 after the middle one."""
    return 2.0 * (h2 * y0 - (h1 + h2) * y1 + h1 * y2) / (h1 * h2 * (h1 + h2))


def _refine_inflection(
    evaluate: Callable[[float], float], low: float, high: float, spacing: float, span: float
) -> Optional[Tuple[float, float]]:
    """Locate the sign change of the second derivative in [low, high].

    Returns (x, radius), radius being how far x is uncertain because of rounding noise,
    or None unless it is a true inflection. A step finer than the sample spacing is tried
    first; the spacing itself always reproduces the sign change seen in the samples. The
    answer is then polished with a smaller step, which must find the sign change again
    right there: across a pole the second difference flips only while its stencil
    straddles the pole.
    """
    x: Optional[float] = None
    for fraction in (CURVATURE_STEP_FRACTION, 1.0):
        x = _curvature_root(evaluate, spacing * fraction, low, high, span, widen=True)
        if x is not None:
            break
    if x is None:
        return None
    reach = spacing * CURVATURE_STEP_FRACTION
    polish_step = reach * _CURVATURE_POLISH_FRACTION
    polish = _second_derivative(evaluate, polish_step)
    # Grow the step while the curvature at the bracket ends is lost in rounding noise (a
    # large constant offset in f, or a large |x|), up to the spacing that found the change
    while polish(x - reach) == 0.0 or polish(x + reach) == 0.0:
        if polish_step >= spacing:
            # Below noise this close to x at any usable step: keep the sampled sign change if
            # f is not exactly straight beside x (the flat stretch between two steps of floor
            # sampled right at its jumps) and the change holds still at twice the step (at a
            # large |x| a pole's curvature drowns too)
            if _is_straight_beside(evaluate, x, reach, spacing):
                return None
            if _step_shift(evaluate, x, spacing, 2.0 * spacing, 2.0 * spacing, span) is None:
                return None
            return (x, reach) if _is_confirmed_inflection(evaluate, x, spacing) else None
        polish_step = min(2.0 * polish_step, spacing)
        polish = _second_derivative(evaluate, polish_step)
    x = _curvature_root(evaluate, polish_step, x - reach, x + reach, span)
    if x is None or not _changes_sign_around(polish, x, _LOCAL_CHECK_STEPS * polish_step):
        return None
    # A true inflection moves by O(step^2) when the step halves; a stencil reaching across
    # a pole puts the sign change one step from the pole, so it moves with the step.
    radius = _noise_radius(evaluate, polish_step, x, reach, span, _ROUNDING_NOISE_FACTOR)
    half = _second_derivative(evaluate, 0.5 * polish_step)
    if half(x - reach) != 0.0 and half(x + reach) != 0.0:
        x_half = _step_shift(evaluate, x, polish_step, 0.5 * polish_step, reach, span)
        if x_half is None:
            return None
        # The bias is O(step^2): the half step's is a third of the shift, which Richardson
        # extrapolation removes; a third of the shift still bounds what is left
        shift = abs(x_half - x)
        x, radius = x_half + (x_half - x) / 3.0, max(radius, shift / 3.0)
    else:
        # The half step drowns in rounding noise (a large |x|): compare with twice the step
        x_double = _step_shift(evaluate, x, polish_step, 2.0 * polish_step, reach, span)
        if x_double is None:
            return None
        radius = max(radius, abs(x_double - x))
    if not _is_confirmed_inflection(evaluate, x, spacing):
        return None
    return x, radius


def _is_straight_beside(evaluate: Callable[[float], float], x: float, offset: float, step: float) -> bool:
    """The second difference with this step is exactly 0 at x - offset or at x + offset.

    Not merely below rounding noise: f is exactly linear there, so its concavity cannot
    change sign at x.
    """
    for side in (-1.0, 1.0):
        stencil = _stencil(evaluate, x + side * offset, step)
        if stencil is not None and _divided_second(*stencil) == 0.0:
            return True
    return False


def _step_shift(
    evaluate: Callable[[float], float], x: float, step: float, other_step: float, reach: float, span: float
) -> Optional[float]:
    """The sign change found with ``other_step`` near the one at x found with ``step``, if it holds still.

    None if it is gone, or moved by more than _STEP_STABILITY of the larger step (beyond
    rounding noise): next to a pole it moves with the step.
    """
    x_other = _curvature_root(evaluate, other_step, x - reach, x + reach, span)
    if x_other is None:
        return None
    tolerance = 2.0 * max(
        _noise_radius(evaluate, step, x, reach, span),
        _noise_radius(evaluate, other_step, x_other, reach, span),
    )
    if abs(x_other - x) > _STEP_STABILITY * max(step, other_step) + tolerance:
        return None
    return x_other


def _changes_sign_around(second: Callable[[float], float], x: float, offset: float) -> bool:
    """``second`` is non-zero with opposite signs at x - offset and x + offset."""
    return changes_sign(second(x - offset), second(x + offset))


def _noise_radius(
    evaluate: Callable[[float], float],
    step: float,
    x: float,
    limit: float,
    span: float,
    factor: float = CURVATURE_NOISE_FACTOR,
) -> float:
    """Half-width around x where the second derivative is lost in rounding noise (at least a few ulps)."""
    second = _second_derivative(evaluate, step, factor)
    radius = max(EPS * span, 4.0 * EPS * abs(x))
    while radius < limit and (second(x - radius) == 0.0 or second(x + radius) == 0.0):
        radius *= 2.0
    return radius


def _curvature_root(
    evaluate: Callable[[float], float], step: float, low: float, high: float, span: float, widen: bool = False
) -> Optional[float]:
    """Where the second derivative (with this step) changes sign in [low, high], else None.

    The ends must differ in sign above rounding noise; the root is then located on the raw
    second difference, which, unlike the noise-zeroed one, has no flat band to stop in.
    With ``widen``, an end whose curvature is lost in noise (the inflection is right next
    to that sample) moves outwards, by at most half the bracket.
    """
    second = _second_derivative(evaluate, step)
    before, after = second(low), second(high)
    widening = (high - low) * _BRACKET_WIDENING
    for _ in range(_BRACKET_WIDENINGS if widen else 0):
        if before != 0.0 and after != 0.0:
            break
        if before == 0.0:
            low -= widening
            before = second(low)
        if after == 0.0:
            high += widening
            after = second(high)
    if not changes_sign(before, after):
        return None

    def raw(x: float) -> float:
        stencil = _stencil(evaluate, x, step)
        return math.nan if stencil is None else _divided_second(*stencil)

    x, value = brent_root(raw, low, high, raw(low), raw(high), xtol=EPS * span)
    return x if math.isfinite(value) else None


def _is_confirmed_inflection(evaluate: Callable[[float], float], x: float, spacing: float) -> bool:
    """f is defined and continuous at x, and the second derivative has opposite signs either side."""
    if not math.isfinite(evaluate(x)):
        return False
    if not _curvature_flips_at(evaluate, x, spacing):
        return False
    return is_continuous_at(evaluate, x, spacing)


def _curvature_flips_at(evaluate: Callable[[float], float], x: float, spacing: float) -> bool:
    """The second derivative has opposite signs either side of x.

    Judged with the sample spacing as step (it resolved the sign change in the samples) at
    two spacings either side. Where f is flat to rounding there (tanh(1e4 x) is exactly
    +/-1 two spacings from 0), the step and offset are halved until both sides are
    resolved; never across a jump, whose sides stay flat at every step.

    Both second differences must also stand clear of the noise measured beside x: f's own
    rounding can be far above the modelled few eps ((x + 1e3) - 1e3 rounds at 1e3, a
    noisy x + 1e-15 * random()), and noise alone changes sign anywhere.
    """
    noise = _side_noise(evaluate, x, spacing)
    step = spacing
    for _ in range(_CONFIRM_HALVINGS + 1):
        second = _second_derivative(evaluate, step)
        before, after = second(x - _INFLECTION_CHECK_STEPS * step), second(x + _INFLECTION_CHECK_STEPS * step)
        if not (math.isfinite(before) and math.isfinite(after)):
            return False
        floor = NOISE_MARGIN * noise / (step * step)
        if abs(before) > floor and abs(after) > floor:
            return changes_sign(before, after)
        step *= 0.5
    return False


def _side_noise(evaluate: Callable[[float], float], x: float, spacing: float) -> float:
    """Rounding noise of f beside x, as the size of a second difference.

    Seven points a non-dyadic fraction of the spacing apart, centred three spacings either
    side of x: their fourth differences remove the smooth curve (up to its fourth
    derivative) but not noise, which rounds to a staircase that looks straight at finer
    dyadic offsets ((x + 1e3) - 1e3 near 0.3125). A noise of amplitude a gives fourth
    differences up to 16 a and second differences up to 4 a, hence the quarter.
    """
    offset = spacing * _SIDE_PROBE_FRACTION
    noise = 0.0
    for side in (-1.0, 1.0):
        centre = x + side * _SIDE_PROBE_DISTANCE * spacing
        values = [evaluate(centre + k * offset) for k in range(-3, 4)]
        for k in range(len(values) - 4):
            y0, y1, y2, y3, y4 = values[k : k + 5]
            fourth = y0 - 4.0 * y1 + 6.0 * y2 - 4.0 * y3 + y4
            if math.isfinite(fourth):
                noise = max(noise, 0.25 * abs(fourth))
    return noise
