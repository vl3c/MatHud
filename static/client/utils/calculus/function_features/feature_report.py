"""Rounded features and the report the tools return."""

from __future__ import annotations

import math
from typing import Callable, List

from utils.calculus.function_features.feature_types import (
    KIND_INFLECTION,
    KIND_INTERSECTION,
    KIND_LOCAL_MAX,
    KIND_LOCAL_MIN,
    KIND_ROOT,
    Extremum,
    FeatureReport,
    FunctionFeature,
    Root,
)

# Significant digits reported: Brent's root finder reaches ~1e-15 relative accuracy,
# an extremum position only ~sqrt(eps) (less where f is flatter), so it gets fewer
_ROOT_DIGITS = 10
_EXTREMUM_X_DIGITS = 8
# More than 10^_FAR_X_MAGNITUDES interval widths from 0 an x keeps more significant digits
# (see _round_x): a root up to 14, which leaves over 40 units of margin over the rounding
# of x itself; an extremum or inflection up to 15, its uncertainty radius setting the decimals
_FAR_X_MAGNITUDES = 3
_ROOT_MAX_DIGITS = 14
_MAX_X_DIGITS = 15
_VALUE_DIGITS = 10
# Function values below this are reported as 0 (sin(pi) is 1.2e-16, not a value to show)
_VALUE_ZERO_FLOOR = 1e-12

_KIND_ORDER = {KIND_ROOT: 0, KIND_INTERSECTION: 0, KIND_LOCAL_MIN: 1, KIND_LOCAL_MAX: 1, KIND_INFLECTION: 2}
_INFLECTION_X_DIGITS = 8


def round_report_value(value: float) -> float:
    """Round a number for a report the way feature values are rounded (10 significant digits)."""
    return _round_value(value, _VALUE_DIGITS, _VALUE_ZERO_FLOOR)


def root_feature(root: Root, kind: str, y: float, span: float) -> FunctionFeature:
    feature: FunctionFeature = {
        "x": _round_x(root.x, _ROOT_DIGITS, span, _ROOT_MAX_DIGITS),
        "y": _round_value(y, _VALUE_DIGITS, _VALUE_ZERO_FLOOR),
        "kind": kind,
    }
    if root.touching:
        feature["touching"] = True
    if root.end is not None:
        feature["zero_interval"] = [
            _round_x(root.x, _ROOT_DIGITS, span, _ROOT_MAX_DIGITS),
            _round_x(root.end, _ROOT_DIGITS, span, _ROOT_MAX_DIGITS),
        ]
    return feature


def extremum_feature(extremum: Extremum, span: float) -> FunctionFeature:
    y = extremum.y
    if extremum.is_on_axis():
        y = 0.0
    # Keep the digits of x that the function values can tell apart
    decimals = -(math.floor(math.log10(extremum.radius)) + 1)
    return {
        "x": _round_x(round(extremum.x, decimals), _EXTREMUM_X_DIGITS, span),
        "y": _round_value(y, _VALUE_DIGITS, _VALUE_ZERO_FLOOR),
        "kind": extremum.kind,
    }


def inflection_feature(evaluate: Callable[[float], float], x: float, radius: float, span: float) -> FunctionFeature:
    # Keep the digits of x that rounding noise and the step's bias leave certain
    decimals = -(math.floor(math.log10(radius)) + 1)
    # y at the precise x, to the precision the uncertainty of x allows (0 at sin's inflections)
    y = evaluate(x)
    slope = abs(evaluate(x + radius) - evaluate(x - radius)) / (2.0 * radius)
    y_floor = max(_VALUE_ZERO_FLOOR, slope * radius) if math.isfinite(slope) else _VALUE_ZERO_FLOOR
    return {
        "x": _round_x(round(x, decimals), _INFLECTION_X_DIGITS, span),
        "y": _round_value(y, _VALUE_DIGITS, y_floor),
        "kind": KIND_INFLECTION,
    }


def _round_x(x: float, digits: int, span: float, max_digits: int = _MAX_X_DIGITS) -> float:
    """Round an x position; positions within 10^-(digits+2) of the interval width of 0 are 0.

    Far from 0 (|x| more than 1000 interval widths) x keeps a digit more for every power
    of ten beyond that, up to ``max_digits`` significant digits: at x = 1e6 + 0.3576 in an
    interval of width 10, eight significant digits would keep only two decimals.
    """
    zero_floor = 10.0 ** -(digits + 2) * span
    if math.isfinite(x) and abs(x) > span > 0:
        extra = math.floor(math.log10(abs(x))) - math.floor(math.log10(span)) - _FAR_X_MAGNITUDES
        digits = max(digits, min(max_digits, digits + extra))
    return _round_value(x, digits, zero_floor)


def _round_value(value: float, digits: int, zero_floor: float) -> float:
    """Round to ``digits`` significant digits; |value| <= zero_floor (and -0.0) become 0.0."""
    if not math.isfinite(value):
        return value
    if abs(value) <= zero_floor:
        return 0.0
    return float(f"{value:.{digits}g}") + 0.0


def build_report(found: List[FunctionFeature], max_results: int, samples: int) -> FeatureReport:
    limit = max(0, int(max_results))
    ordered = sorted(found, key=lambda feature: (feature["x"], _KIND_ORDER.get(feature["kind"], 2)))
    return {
        "features": ordered[:limit],
        "total_found": len(ordered),
        "truncated": len(ordered) > limit,
        "samples": int(samples),
    }
