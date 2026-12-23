"""Finite sums and products, closed forms of standard series and convergence tests."""

from __future__ import annotations

import math
import re
from typing import List, Optional, Union, cast

from utils.algebra import number_theory
from utils.calculus.limits import limit
from utils.calculus.mathjs_probes import compiled_evaluator

Number = Union[int, float]

MAX_SERIES_TERMS = 100000


def summation(expression: str, variable: str, start: int, end: int) -> Number:
    """Compute sum of expression for integer values from start to end.

    Calculates Σ expression for variable = start to end with math.js, adding the terms
    with math.fsum. The variable is passed in math.js's scope, which overrides its
    constants, so an index named i or e works.

    Args:
        expression: Mathematical expression containing the variable
        variable: Variable name to substitute (e.g., "n")
        start: Starting integer value (inclusive)
        end: Ending integer value (inclusive)

    Returns:
        The sum, an int when it is whole (0 for an empty range, start > end); a number, not
        text, so 3*summation(...) multiplies it

    Raises:
        ValueError: If there are more than MAX_SERIES_TERMS terms, or a term is not a finite real number
    """
    terms = _series_terms("summation", expression, variable, start, end)
    return _series_value(math.fsum(terms))


def _series_terms(name: str, expression: str, variable: str, start: int, end: int) -> List[float]:
    """The values of expression (math.js, or Python's ** spelling) for variable = start .. end."""
    start = int(start)
    end = int(end)
    if start > end:
        return []
    term_count = end - start + 1
    if term_count > MAX_SERIES_TERMS:
        raise ValueError(f"{name} supports at most {MAX_SERIES_TERMS} terms")
    from utils.cas.inequality_solver import InequalitySolver

    # evaluate_expression hands the quoted term over in Python syntax (k**2); k(k+1) is a
    # product, not a call, as simplify's sums read it
    text = str(expression).replace("**", "^")
    try:
        text = str(InequalitySolver.prepared(text))
    except Exception:
        pass  # math.js says what it cannot read
    evaluate = compiled_evaluator(text)
    terms: List[float] = []
    for index in range(start, end + 1):
        value = evaluate({variable: index})
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{expression} is not a finite real number at {variable} = {index}")
        terms.append(float(value))
    return terms


def _series_value(total: float) -> Number:
    """A sum or product: an int when it is whole and exact in a float."""
    if not math.isfinite(total):
        raise ValueError("the result is too large to represent")
    if total.is_integer() and abs(total) < 2.0**53:
        return int(total)
    return total


def product(expression: str, variable: str, start: int, end: int) -> Number:
    """Compute product of expression for integer values from start to end.

    Calculates Π expression for variable = start to end with math.js (see summation).

    Args:
        expression: Mathematical expression containing the variable
        variable: Variable name to substitute (e.g., "n")
        start: Starting integer value (inclusive)
        end: Ending integer value (inclusive)

    Returns:
        The product, an int when it is whole (1 for an empty range, start > end)

    Raises:
        ValueError: If there are more than MAX_SERIES_TERMS terms, or a term is not a finite real number
    """
    total = 1.0
    for value in _series_terms("product", expression, variable, start, end):
        total *= value
    return _series_value(total)


def arithmetic_sum(first: Number, diff: Number, n: int) -> Number:
    """Sum of arithmetic series using closed-form formula.

    Calculates S_n = n/2 * (2a + (n-1)d) where:
    - a is the first term
    - d is the common difference
    - n is the number of terms

    Args:
        first: First term of the arithmetic sequence (a)
        diff: Common difference between consecutive terms (d)
        n: Number of terms to sum (a whole number)

    Returns:
        Number: Sum of the arithmetic series; exact for integer inputs

    Raises:
        ValueError: If n < 1
        TypeError: If n is not a whole number
    """
    return cast(Number, number_theory.arithmetic_sum(first, diff, n))


def geometric_sum(first: Number, ratio: Number, n: int) -> Number:
    """Sum of finite geometric series using closed-form formula.

    Calculates S_n = a(1-r^n)/(1-r) for r != 1, or S_n = a*n for r = 1
    where:
    - a is the first term
    - r is the common ratio
    - n is the number of terms

    Args:
        first: First term of the geometric sequence (a)
        ratio: Common ratio between consecutive terms (r)
        n: Number of terms to sum (a whole number)

    Returns:
        Number: Sum of the geometric series; exact for integer inputs
        (geometric_sum(1, 2, 64) is 2^64 - 1)

    Raises:
        ValueError: If n < 1 or the sum is too large to represent
        TypeError: If n is not a whole number
    """
    return cast(Number, number_theory.geometric_sum(first, ratio, n))


def geometric_sum_infinite(first: Number, ratio: Number) -> Number:
    """Sum of infinite geometric series.

    Calculates S = a/(1-r) where |r| < 1
    where:
    - a is the first term
    - r is the common ratio

    Args:
        first: First term of the geometric sequence (a)
        ratio: Common ratio between consecutive terms (r), must satisfy |r| < 1

    Returns:
        Number: Sum of the infinite geometric series

    Raises:
        ValueError: If |ratio| >= 1 (series diverges)
    """
    if abs(ratio) >= 1:
        raise ValueError("Infinite geometric series diverges when |ratio| >= 1")
    result = first / (1 - ratio)
    # Return integer if it's a whole number
    if result == int(result):
        return int(result)
    return result


def ratio_test(expression: str, n_var: str) -> str:
    """Apply the ratio test for series convergence.

    Calculates L = lim |a_{n+1}/a_n| as n -> infinity
    - If L < 1: series converges absolutely
    - If L > 1 or L = infinity: series diverges
    - If L = 1: test is inconclusive

    Args:
        expression: Expression for the nth term a_n (e.g., "1/n!")
        n_var: Variable name representing n (e.g., "n")

    Returns:
        str: "Converges", "Diverges", or "Inconclusive" with the limit value
    """
    from expressions.compiled_expression import substitute_variable

    try:
        # Create a_{n+1} by substituting n -> n+1
        next_term = str(substitute_variable(str(expression), str(n_var), f"({n_var}+1)"))
        # L = lim |a_{n+1}/a_n|
        ratio_expr = f"({next_term})/({expression})"
        return _classify_series_limit(ratio_expr, f"abs({ratio_expr})", n_var)
    except Exception as e:
        return f"Error: {e}"


def root_test(expression: str, n_var: str) -> str:
    """Apply the root test for series convergence.

    Calculates L = lim |a_n|^{1/n} as n -> infinity
    - If L < 1: series converges absolutely
    - If L > 1 or L = infinity: series diverges
    - If L = 1: test is inconclusive

    Args:
        expression: Expression for the nth term a_n (e.g., "(1/2)^n")
        n_var: Variable name representing n (e.g., "n")

    Returns:
        str: "Converges", "Diverges", or "Inconclusive" with the limit value
    """
    try:
        # L = lim |a_n|^{1/n}
        root_expr = f"({expression})^(1/{n_var})"
        return _classify_series_limit(root_expr, f"(abs({expression}))^(1/{n_var})", n_var)
    except Exception as e:
        return f"Error: {e}"


def _classify_series_limit(expression: str, abs_expression: str, n_var: str) -> str:
    """Classify L = |lim expression| as n -> infinity for the ratio and root tests.

    The limit of ``expression`` is taken first and its absolute value used; the limit of
    ``abs_expression`` (already wrapped in abs) is the fallback when that is not numeric.
    """
    limit_result = limit(expression, n_var, "inf")
    value = _numeric_limit_value(limit_result)
    if value is None:
        limit_result = limit(abs_expression, n_var, "inf")
        if "Error" in limit_result:
            return f"Error computing limit: {limit_result}"
        value = _numeric_limit_value(limit_result)
        if value is None:
            # Limit is symbolic or could not be computed
            return f"Inconclusive (L = {limit_result})"

    L = abs(value)
    if math.isinf(L):
        return "Diverges (L = infinity)"
    L_text = f"{L:.12g}"
    if abs(L - 1) <= 1e-9:
        return f"Inconclusive (L = {L_text})"
    if L < 1:
        return f"Converges (L = {L_text})"
    return f"Diverges (L = {L_text})"


def _numeric_limit_value(limit_result: str) -> Optional[float]:
    """Numerically evaluate a limit() result (e.g. "exp(-1)", "Infinity", "0 (numeric estimate; ...)").

    Returns None for errors, unevaluated limits, limits that do not exist, and non-numeric results.
    """
    if "Error" in limit_result or "limit" in limit_result:
        return None
    # limit() notes a numeric estimate or a one-sided limit after the value
    annotated = re.match(r"^(\S+) \((?:numeric estimate|one-sided)", limit_result)
    if annotated:
        limit_result = annotated.group(1)
    from utils.cas.symbolic_checks import SymbolicChecks

    text = limit_result.strip()
    if text in ("Infinity", "+Infinity"):
        return float("inf")
    if text == "-Infinity":
        return float("-inf")
    value = SymbolicChecks.numeric_value(text)
    return None if value is None else float(value)


def p_series_test(p: Number) -> str:
    """Check if a p-series converges.

    A p-series is sum(1/n^p) for n = 1 to infinity.
    - Converges if p > 1
    - Diverges if p <= 1

    Args:
        p: The exponent in the p-series (1/n^p)

    Returns:
        str: "Converges" if p > 1, "Diverges" if p <= 1
    """
    if p > 1:
        return "Converges"
    else:
        return "Diverges"
