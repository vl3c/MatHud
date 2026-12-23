"""Asymptotes, point discontinuities and corners of a function given as text."""

from __future__ import annotations

import math
import re
from typing import List, Optional, Set, Tuple, Union, cast

from browser import window

from expressions.expression_functions import rename_for_mathjs, replace_absolute_bars
from expressions.expression_validator import ExpressionValidator
from utils.algebra.polynomial_roots import polynomial_root_values
from utils.calculus.expression_parts import X_TOKEN_PATTERN, find_denominators, function_call_arguments
from utils.calculus.mathjs_probes import mathjs_probe_evaluator, singularity_probe_evaluator
from utils.calculus.numeric_limits import limit_at_infinity
from utils.calculus.pole_probes import classify_poles, merge_close_points, nearest_other_distance
from utils.calculus.zero_scan import scanned_zeros
from utils.cas.cas_text import top_level_items

Number = Union[int, float]


def calculate_vertical_asymptotes(
    function_string: str,
    left_bound: Optional[Number] = None,
    right_bound: Optional[Number] = None,
) -> List[float]:
    """Calculate vertical asymptotes of a function within given bounds"""
    return _vertical_asymptotes_and_discontinuities(function_string, left_bound, right_bound)[0]


def _vertical_asymptotes_and_discontinuities(
    function_string: str,
    left_bound: Optional[Number] = None,
    right_bound: Optional[Number] = None,
) -> Tuple[List[float], List[float]]:
    """Return (vertical asymptotes, point discontinuities) found from the expression text.

    Log asymptotes come from the text. A zero of a denominator, or a pole of a tan() in the
    expression, is classified by sampling f beside it (_is_asymptote_at_denominator_zero):
    an asymptote if f grows on either side, otherwise a point discontinuity (a hole such as
    (x^2-1)/(x-1) at x = 1 or x/tan(x) at pi/2, a jump, or a bounded oscillation such as
    sin(1/x) at 0). Candidates closer than _PROBE_SAME_POINT (relative) are one point, and
    with bounds only points within them are listed.
    """
    # Standardize the function string; bars become abs() here only (the stored text keeps
    # them), so ln|x| and 1/|x| show their log argument and denominator
    function_string = replace_absolute_bars(ExpressionValidator.fix_math_expression(function_string))
    log_zeros: List[float] = []
    denominator_zeros: List[float] = []

    # For logarithmic functions: where the (first) argument is zero
    left = left_bound if left_bound is not None else -1000
    right = right_bound if right_bound is not None else 1000
    for log_argument in function_call_arguments(function_string, "log|ln|log10|log2"):
        arguments = top_level_items(log_argument)
        if arguments:
            log_zeros.extend(_real_zeros_in_x(arguments[0], left, right))

    # For rational functions: where any denominator that depends on x is zero
    for denominator in find_denominators(function_string):
        denominator_zeros.extend(_real_zeros_in_x(denominator, left, right))

    # For tangent functions (word boundary so atan/arctan are excluded)
    tangent_poles: List[float] = []
    for tan_argument in function_call_arguments(function_string, "tan"):
        tangent_poles.extend(_tangent_asymptotes(tan_argument, left, right))

    log_zeros = merge_close_points(log_zeros)
    denominator_zeros = merge_close_points(denominator_zeros)
    tangent_poles = merge_close_points(tangent_poles)
    singular_points = merge_close_points(log_zeros + denominator_zeros + tangent_poles)

    vertical_asymptotes: List[float] = list(log_zeros)
    discontinuities: List[float] = []
    evaluate = singularity_probe_evaluator(function_string)
    for points in (denominator_zeros, tangent_poles):
        asymptotes_found, holes_found = classify_poles(evaluate, points, singular_points)
        vertical_asymptotes.extend(asymptotes_found)
        discontinuities.extend(holes_found)

    def within_bounds(x: float) -> bool:
        return (left_bound is None or x >= left_bound) and (right_bound is None or x <= right_bound)

    asymptotes = [x for x in merge_close_points(vertical_asymptotes) if within_bounds(x)]
    holes = [
        x
        for x in merge_close_points(discontinuities)
        if within_bounds(x) and nearest_other_distance(asymptotes, x, include_same=True) != 0.0
    ]
    return asymptotes, holes


def _real_zeros_in_x(expression: str, left: Number = -1000, right: Number = 1000) -> List[float]:
    """The real zeros of an expression in x: every one of a polynomial (from its
    coefficients), else those the scan finds in [left, right] (scanned_zeros); [] when it
    has none or cannot be evaluated."""
    if not re.search(X_TOKEN_PATTERN, expression):
        return []
    roots = polynomial_root_values([expression], "x")
    if roots is not None:
        return [root.real for root in roots if abs(root.imag) <= 1e-9 * max(1.0, abs(root.real))]
    evaluate = mathjs_probe_evaluator(expression)
    if evaluate is None:
        return []
    return cast(List[float], scanned_zeros(evaluate, float(left), float(right)))


def _tangent_asymptotes(argument: str, left: Number, right: Number) -> List[float]:
    """Return the asymptotes of tan(argument) within [left, right] for a linear argument a*x + b."""
    try:
        compiled = window.math.compile(rename_for_mathjs(argument))
        offset = float(compiled.evaluate({"x": 0}))
        slope = float(compiled.evaluate({"x": 1})) - offset
        for probe in (-2.5, 3.7):
            expected = offset + slope * probe
            if abs(float(compiled.evaluate({"x": probe})) - expected) > 1e-9 * max(1.0, abs(expected)):
                return []  # non-linear argument: leave it to numeric discontinuity detection
    except Exception:
        return []
    if slope == 0 or not math.isfinite(slope) or not math.isfinite(offset):
        return []

    # Asymptotes occur where slope*x + offset = pi/2 + n*pi
    n_at_left = (slope * left + offset - math.pi / 2) / math.pi
    n_at_right = (slope * right + offset - math.pi / 2) / math.pi
    first_n = math.floor(min(n_at_left, n_at_right)) - 1
    last_n = math.ceil(max(n_at_left, n_at_right)) + 1
    asymptotes = []
    for n in range(first_n, last_n + 1):
        x = (math.pi / 2 + n * math.pi - offset) / slope
        if left <= x <= right:
            asymptotes.append(x)
    return asymptotes


def calculate_horizontal_asymptotes(function_string: str) -> List[float]:
    """Calculate horizontal asymptotes of a function: the limit at +inf and at -inf, where finite.

    The limits are estimated numerically (limit_at_infinity), never by asking the server:
    every drawn function needs them.
    """
    evaluate = mathjs_probe_evaluator(function_string)
    if evaluate is None:
        return []
    horizontal_asymptotes: List[float] = []
    for sign in (1.0, -1.0):
        value = limit_at_infinity(evaluate, sign)
        if value is not None:
            horizontal_asymptotes.append(value)
    return sorted(horizontal_asymptotes)


def calculate_asymptotes_and_discontinuities(
    function_string: str,
    left_bound: Optional[Number] = None,
    right_bound: Optional[Number] = None,
) -> Tuple[List[float], List[float], List[float]]:
    """Calculate vertical and horizontal asymptotes and point discontinuities of a function"""
    # Standardize the function string
    function_string = ExpressionValidator.fix_math_expression(function_string)
    vertical_asymptotes, denominator_discontinuities = _vertical_asymptotes_and_discontinuities(
        function_string, left_bound, right_bound
    )
    horizontal_asymptotes = calculate_horizontal_asymptotes(function_string)
    point_discontinuities = calculate_point_discontinuities(function_string, left_bound, right_bound)
    # Denominator zeros and tan() poles that are not asymptotes (holes, jumps, bounded
    # oscillations); a set, since tan(10*x) alone has thousands
    listed = set(point_discontinuities)
    for point in denominator_discontinuities:
        within_bounds = (left_bound is None or point >= left_bound) and (right_bound is None or point <= right_bound)
        if within_bounds and point not in listed:
            listed.add(point)
            point_discontinuities.append(point)
    return vertical_asymptotes, horizontal_asymptotes, sorted(point_discontinuities)


# floor/ceil steps listed at most (floor(x) on [-1e9, 1e9] would list 2e9 integers); each
# is saved, copied into undo snapshots and sent with the canvas state
_MAX_LISTED_STEPS = 200


def calculate_point_discontinuities(
    function_string: str,
    left_bound: Optional[Number] = None,
    right_bound: Optional[Number] = None,
) -> List[float]:
    """Calculate point discontinuities of a function within given bounds"""
    # Standardize the function string
    function_string = ExpressionValidator.fix_math_expression(function_string)
    point_discontinuities_set: Set[float] = set()

    # For piecewise functions (indicated by presence of conditional operators)
    # Match both Python-style (if/else) and mathematical notation (<, >, etc.)
    if any(op in function_string for op in ["if", "else", "<", ">", "<=", ">=", "=="]):
        # Extract transition points from conditions
        # Handle both styles of conditions
        condition_patterns = [
            r"(?:<=|>=|<|>|==)\s*(-?\d*\.?\d+)",  # Mathematical notation
            r"if\s+x\s*(?:<=|>=|<|>|==)\s*(-?\d*\.?\d+)",  # Python if notation
            r"(?:<=|>=|<|>|==)\s*x\s*(?:<=|>=|<|>|==)\s*(-?\d*\.?\d+)",  # Double conditions
        ]
        for pattern in condition_patterns:
            matches = re.findall(pattern, function_string)
            point_discontinuities_set.update(float(x) for x in matches)

    # For floor(x) and ceil(x): each integer within the bounds, when there are few enough
    # to list. Only for the argument x itself (floor(x + 0.5) steps at half-integers); the
    # renderer finds the steps numerically either way.
    if "floor" in function_string or "ceil" in function_string:
        arguments = function_call_arguments(function_string, "floor|ceil")
        if left_bound is not None and right_bound is not None and arguments:
            left = math.ceil(left_bound)
            right = math.floor(right_bound)
            plain = all(argument.strip() == "x" for argument in arguments)
            if plain and right - left < _MAX_LISTED_STEPS:
                point_discontinuities_set.update(range(left, right + 1))

    # Convert to list and sort
    point_discontinuities_list = sorted(point_discontinuities_set)

    # Filter points within bounds if provided
    if left_bound is not None and right_bound is not None:
        point_discontinuities_list = [x for x in point_discontinuities_list if left_bound <= x <= right_bound]

    return point_discontinuities_list


def calculate_corner_points(
    function_string: str,
    left_bound: Optional[Number] = None,
    right_bound: Optional[Number] = None,
) -> List[float]:
    """The x where an abs() argument is zero: corners of the graph, where it stays continuous.

    abs(x) at 0 and abs(x-1)+abs(x+2) at -2 and 1 are corners, not discontinuities; the
    renderer samples them exactly and searches use them as breakpoints. Bars are read as
    abs() here. With bounds only corners within them are listed; without, [-1000, 1000]
    is scanned.
    """
    function_string = replace_absolute_bars(ExpressionValidator.fix_math_expression(function_string))
    if "abs" not in function_string:
        return []
    scan_left = float(left_bound) if left_bound is not None else -1000.0
    scan_right = float(right_bound) if right_bound is not None else 1000.0
    corners: Set[float] = set()
    for abs_argument in function_call_arguments(function_string, "abs"):
        corners.update(_real_zeros_in_x(abs_argument, scan_left, scan_right))
    return [x for x in sorted(corners) if scan_left <= x <= scan_right]
