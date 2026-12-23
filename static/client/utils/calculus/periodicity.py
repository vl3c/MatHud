"""Whether a function repeats, from samples of it."""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple, Union

Number = Union[int, float]


def detect_function_periodicity(
    eval_func: Any,
    test_range: float = 20.0,
    probe_count: int = 20,
    range_hint: Optional[float] = None,
) -> Tuple[bool, Optional[float]]:
    """
    Detect if a function is periodic by probing for oscillations.

    Tests the function over a range centered at 0 to detect if
    midpoints deviate from chords, indicating oscillation.

    Args:
        eval_func: Function to evaluate y = f(x)
        test_range: Base range to test over (centered at 0)
        probe_count: Number of probe segments
        range_hint: Optional hint from function bounds to scale test_range

    Returns:
        Tuple of (is_periodic, estimated_period or None)
    """
    # Scale test_range based on range_hint for long-period functions
    if range_hint is not None and range_hint > test_range:
        test_range = min(range_hint, 1000.0)

    left = -test_range / 2
    segment_width = test_range / probe_count
    deviation_count = 0

    for i in range(probe_count):
        seg_left = left + i * segment_width
        seg_right = seg_left + segment_width
        seg_mid = (seg_left + seg_right) / 2
        try:
            y_left = eval_func(seg_left)
            y_mid = eval_func(seg_mid)
            y_right = eval_func(seg_right)
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in [y_left, y_mid, y_right]):
                continue
            expected_mid = (y_left + y_right) / 2
            deviation = abs(y_mid - expected_mid)
            amplitude = abs(y_right - y_left) / 2
            if amplitude > 0.01 and deviation > amplitude * 0.1:
                deviation_count += 1
        except Exception:
            continue

    if deviation_count >= probe_count // 4:
        estimated_periods = deviation_count
        estimated_period = test_range / estimated_periods
        return True, estimated_period

    return False, None
