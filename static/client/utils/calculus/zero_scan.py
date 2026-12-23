"""Zeros of a function on an interval, found on a grid of samples."""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, cast

# The zero scan samples this many points and lists at most this many zeros, those nearest 0 first.
_ZERO_SCAN_POINTS = 4001
_MAX_SCANNED_ZEROS = 500
# Zeros closer than this many sample steps mean the scan may skip some (sin(10x) sampled every
# 0.5): the middle 1/_FINE_SCAN_RATIO of the range is scanned again, that much finer.
_CLOSE_ZEROS_STEPS = 4
_FINE_SCAN_RATIO = 40


def scanned_zeros(evaluate: Callable[[float], Optional[float]], left: float, right: float) -> List[float]:
    """The zeros of f in [left, right]: exact zeros at samples, sign changes between
    neighbouring samples narrowed to 1e-12 (relative), and touching zeros (1 - cos(x) at 0)
    at small local minima of |f| (_touching_zeros). A sign change where |f| does not shrink
    towards it is a pole or a jump, not a zero; a run of zero samples (an underflow such as
    e^(-x) far out, or a stretch where f is 0) gives no zeros.

    At most _MAX_SCANNED_ZEROS, those nearest 0 (or the end of the range nearest it). When
    zeros lie closer together than the samples resolve, the middle of the range is scanned
    again, finer, so the zeros there are all listed (1/sin(10x) on [-1000, 1000]).
    """
    if not (math.isfinite(left) and math.isfinite(right)) or left >= right:
        return []
    center = min(max(0.0, left), right)
    zeros = _grid_zeros(evaluate, left, right, center)
    step = (right - left) / (_ZERO_SCAN_POINTS - 1)
    if any(b - a < _CLOSE_ZEROS_STEPS * step for a, b in zip(zeros, zeros[1:])):
        half = (right - left) / _FINE_SCAN_RATIO / 2
        inner_left, inner_right = max(left, center - half), min(right, center + half)
        inner = _grid_zeros(evaluate, inner_left, inner_right, center)
        zeros = inner + [zero for zero in zeros if not inner_left <= zero <= inner_right]
    nearest = sorted(zeros, key=lambda zero: abs(zero - center))[:_MAX_SCANNED_ZEROS]
    return sorted(nearest)


def _grid_zeros(evaluate: Callable[[float], Optional[float]], left: float, right: float, center: float) -> List[float]:
    """The zeros scanned_zeros finds on one grid of [left, right], sorted; the sign changes
    nearest center are narrowed first, up to _MAX_SCANNED_ZEROS."""
    count = _ZERO_SCAN_POINTS
    step = (right - left) / (count - 1)
    xs = [left + index * step for index in range(count - 1)] + [right]
    values = [evaluate(x) for x in xs]
    zeros: List[float] = []
    changes: List[int] = []
    for index, value in enumerate(values):
        if value == 0:
            neighbours = values[max(0, index - 1) : index] + values[index + 1 : index + 2]
            if all(other is not None and other != 0 for other in neighbours):
                zeros.append(xs[index])
            continue
        following = values[index + 1] if index + 1 < count else None
        if value is None or following is None or following == 0 or (value < 0) == (following < 0):
            continue
        changes.append(index)
    changes.sort(key=lambda index: abs(xs[index] - center))
    for index in changes:
        if len(zeros) >= _MAX_SCANNED_ZEROS:
            break
        zero = _sign_change_zero(evaluate, xs[index], xs[index + 1], cast(float, values[index]))
        if zero is not None:
            zeros.append(zero)
    return sorted(zeros + _touching_zeros(evaluate, xs, values, center))


# A local minimum of |f| below this fraction of the median |f| is searched for a touching zero
_TOUCHING_FRACTION = 1e-2
_MAX_TOUCHING_SEARCHES = 200
# Samples smaller than this are underflow, not the sides of a touching zero
_UNDERFLOW_SIZE = 1e-100


def _touching_zeros(
    evaluate: Callable[[float], Optional[float]],
    xs: Sequence[float],
    values: Sequence[Optional[float]],
    center: float = 0.0,
) -> List[float]:
    """Zeros where f touches 0 without changing sign between samples: the minimum of |f|
    found by golden-section search beside a small local minimum of the samples, kept when
    |f| there is rounding noise (below 1e-10 of the neighbouring samples). The minima
    nearest center are searched first, up to _MAX_TOUCHING_SEARCHES."""
    sizes = sorted(abs(value) for value in values if value is not None and value != 0)
    if not sizes:
        return []
    small = _TOUCHING_FRACTION * sizes[len(sizes) // 2]
    found: List[float] = []
    searched = 0
    for index in sorted(range(1, len(values) - 1), key=lambda index: abs(xs[index] - center)):
        before, value, after = values[index - 1], values[index], values[index + 1]
        if before is None or value is None or after is None or value == 0 or abs(value) > small:
            continue
        if not ((before < 0) == (value < 0) == (after < 0)) or not abs(before) > abs(value) <= abs(after):
            continue
        searched += 1
        if searched > _MAX_TOUCHING_SEARCHES:
            break
        if max(abs(before), abs(after)) < _UNDERFLOW_SIZE:
            continue  # e^(-x) far out: values near underflow, not a zero
        location = _golden_zero(evaluate, xs[index - 1], xs[index + 1])
        if location is None:
            continue
        reached = evaluate(location)
        if reached is not None and abs(reached) <= 1e-10 * max(1.0, abs(before), abs(after)):
            found.append(location)
    return found


def _golden_zero(evaluate: Callable[[float], Optional[float]], low: float, high: float) -> Optional[float]:
    """The minimum of |f| on [low, high] by golden-section search (to 1e-12 relative)."""
    ratio = (math.sqrt(5) - 1) / 2

    def size(x: float) -> float:
        value = evaluate(x)
        return math.inf if value is None else abs(value)

    first, second = high - ratio * (high - low), low + ratio * (high - low)
    first_size, second_size = size(first), size(second)
    for _ in range(120):
        if high - low <= 1e-12 * max(1.0, abs(low), abs(high)):
            break
        if first_size <= second_size:
            high, second, second_size = second, first, first_size
            first = high - ratio * (high - low)
            first_size = size(first)
        else:
            low, first, first_size = first, second, second_size
            second = low + ratio * (high - low)
            second_size = size(second)
    middle = (low + high) / 2
    return middle if math.isfinite(size(middle)) else None


def _sign_change_zero(
    evaluate: Callable[[float], Optional[float]], low: float, high: float, low_value: float
) -> Optional[float]:
    """The sign change between low and high narrowed to 1e-12 (relative); None when |f| there
    is not far below its values at low and high (a pole or a jump).

    Illinois false position, with a bisection step whenever three steps have not halved
    the bracket, so a smooth zero takes about 10 evaluations instead of 40 and a pole
    still narrows like bisection.
    """
    high_value = evaluate(high)
    if high_value is None:
        return None
    edge = max(abs(low_value), abs(high_value))
    weighted_low, weighted_high = low_value, high_value
    last_side = 0
    checkpoint, steps_since = high - low, 0
    for _ in range(200):
        width = high - low
        if width <= 1e-12 * max(1.0, abs(low), abs(high)):
            break
        if steps_since >= 3 and width > checkpoint / 2:
            middle = (low + high) / 2
        else:
            middle = high - weighted_high * width / (weighted_high - weighted_low)
            if not low < middle < high:
                middle = (low + high) / 2
        steps_since += 1
        value = evaluate(middle)
        if value is None:
            return None
        if value == 0:
            return middle
        if (value < 0) == (low_value < 0):
            low, low_value, weighted_low = middle, value, value
            if last_side == -1:
                weighted_high /= 2
            last_side = -1
        else:
            high, high_value, weighted_high = middle, value, value
            if last_side == 1:
                weighted_low /= 2
            last_side = 1
        if high - low <= checkpoint / 2:
            checkpoint, steps_since = high - low, 0
    middle = (low + high) / 2
    value = evaluate(middle)
    if value is None or abs(value) > 1e-6 * edge:
        return None
    return middle
