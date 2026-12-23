"""When points and coordinates count as the same, and the rounding of reported numbers."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

# Rounding units (of every term of a computation) within which a gap is zero: a line or
# circle that close to touching is tangent, and a coordinate that close is the same
ROUNDING_UNITS = 16.0
# Distance (relative to the objects' size, plus coordinate rounding) within which parallel
# lines are one line, circles are one circle, and a degenerate point lies on an object
ON_OBJECT_TOLERANCE = 1e-10
# Slack of a segment parameter beyond [0, 1] and of an angle beyond an arc's ends
T_SLACK = 1e-10
ANGLE_SLACK = 1e-9
# Points closer than this (relative to their size) are one point
MERGE_TOLERANCE = 1e-9
# A point this close (relative to its size) to an overlap's end is part of the overlap
ABSORB_TOLERANCE = 1e-7
# Rounding units of the coordinates within which two computed points are one point
SAME_POINT_ULPS = 4.0
# An implicit value within this many rounding units of its terms counts as zero
NOISE_FACTOR = 64.0
EPS = 2.220446049250313e-16
_REPORT_DIGITS = 10
# Most significant digits a coordinate can need (a small object far from the origin)
_MAX_DIGITS = 17
_ZERO_FLOOR = 1e-12
TWO_PI = 2.0 * math.pi

Point2 = Tuple[float, float]


def largest(*values: float) -> float:
    return max(abs(value) for value in values)


def coincidence_tolerance(size: float, *coordinates: float) -> float:
    """How far apart two things may be and still be one: 1e-10 of the objects' size, plus the
    rounding of their coordinates (never a fraction of the coordinates themselves)."""
    largest_coordinate = max((abs(c) for c in coordinates), default=0.0)
    return ON_OBJECT_TOLERANCE * size + ROUNDING_UNITS * EPS * largest_coordinate


def minus(p: Point2, q: Point2) -> Point2:
    return (p[0] - q[0], p[1] - q[1])


def distance_between(p: Point2, q: Point2) -> float:
    return math.hypot(p[0] - q[0], p[1] - q[1])


def same_point(p: Point2, q: Point2, size: float, tolerance: float = MERGE_TOLERANCE) -> bool:
    """p and q are one point: within ``tolerance`` of the objects' size, plus coordinate rounding."""
    magnitude = max(abs(p[0]), abs(p[1]), abs(q[0]), abs(q[1]))
    limit = tolerance * size + SAME_POINT_ULPS * EPS * magnitude
    return math.hypot(p[0] - q[0], p[1] - q[1]) <= limit


def round_pair(pair: Sequence[float], size: float) -> List[float]:
    """Round a point's coordinates to 10 significant digits of the object's size.

    Near the origin that is 10 significant digits; a small object far from it keeps more,
    so points a radius apart stay apart, but never digits below the rounding of the
    coordinates themselves (1000000.000005, not 1000000.0000049999). Values within rounding
    of zero, or within 1e-12 of the size, are 0.
    """
    magnitude = max(1.0, abs(pair[0]), abs(pair[1]))
    digits = _REPORT_DIGITS
    if 0.0 < size < magnitude:
        digits = min(_MAX_DIGITS, _REPORT_DIGITS + int(math.ceil(math.log10(magnitude / size))))
    resolution = ROUNDING_UNITS * EPS * magnitude
    floor = max(_ZERO_FLOOR * min(magnitude, size), resolution)
    return [_round_digits(value, digits, floor, resolution) for value in pair[:2]]


def _round_digits(value: float, digits: int, floor: float, resolution: float) -> float:
    """``digits`` significant digits, but no decimal finer than ``resolution``."""
    if not math.isfinite(value):
        return value
    if abs(value) <= floor:
        return 0.0
    significant_decimals = digits - 1 - int(math.floor(math.log10(abs(value))))
    resolved_decimals = -int(math.floor(math.log10(resolution)))
    if 0 <= resolved_decimals < significant_decimals:
        return float(f"{value:.{resolved_decimals}f}") + 0.0
    return float(f"{value:.{digits}g}") + 0.0


def round_reported(value: float, size: float = 1.0) -> float:
    """10 significant digits; values within 1e-12 of ``size`` of zero (and -0.0) are 0.0."""
    if not math.isfinite(value):
        return value
    if abs(value) <= _ZERO_FLOOR * size:
        return 0.0
    return float(f"{value:.{_REPORT_DIGITS}g}") + 0.0
