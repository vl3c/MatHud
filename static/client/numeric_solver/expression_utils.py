"""
Expression utilities for the numeric solver.

Provides variable detection, residual conversion, and evaluation functions.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence

from browser import window

from expressions.expression_functions import rename_for_mathjs


# Math function names to exclude from variable detection
MATH_FUNCTIONS = frozenset(
    {
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "log",
        "ln",
        "log10",
        "log2",
        "exp",
        "sqrt",
        "cbrt",
        "abs",
        "sign",
        "floor",
        "ceil",
        "round",
        "min",
        "max",
        "mod",
        "pow",
        "pi",
        "e",
    }
)


# Single ASCII or Greek letters that are not part of longer words, or Δ/δ followed by ASCII
# letters or digits, which name one quantity (Δx, δt) as in ExpressionValidator.
_LETTER = "a-zA-ZΑ-Ωα-ω"
_VARIABLE_PATTERN = re.compile(rf"(?<![{_LETTER}])([Δδ][a-zA-Z0-9]+|[{_LETTER}])(?![{_LETTER}])")

# Greek letters that are constants rather than variables
_GREEK_CONSTANTS = frozenset({"π"})


def detect_variables(equations: Sequence[str]) -> List[str]:
    """Extract single-letter variable names from equations.

    Letters may be ASCII or Greek (θ, α); Δ or δ followed by ASCII letters or digits
    is one name (Δx). Excludes math function names like sin, cos, log, and π.

    Args:
        equations: List of equation strings.

    Returns:
        Sorted list of unique variable names.
    """
    variables: set[str] = set()

    for eq in equations:
        for match in _VARIABLE_PATTERN.findall(eq):
            if match.lower() not in MATH_FUNCTIONS and match not in _GREEK_CONSTANTS:
                variables.add(match)

    return sorted(variables)


def equation_to_residual(equation: str) -> str:
    """Convert an equation to residual form.

    If the equation contains '=', converts 'LHS = RHS' to '(LHS) - (RHS)'.
    Otherwise returns the equation as-is (assumed equal to 0).

    Args:
        equation: Equation string, possibly containing '='.

    Returns:
        Residual expression string, with functions renamed for math.js.
    """
    if "=" in equation:
        parts = equation.split("=", 1)
        lhs = parts[0].strip()
        rhs = parts[1].strip()
        return rename_for_mathjs(f"({lhs}) - ({rhs})")
    return rename_for_mathjs(equation)


def evaluate_residuals(
    residual_exprs: Sequence[str],
    variables: Sequence[str],
    values: Sequence[float],
) -> Optional[List[float]]:
    """Evaluate all residual expressions at given variable values.

    Args:
        residual_exprs: Residual expressions from equation_to_residual (already renamed for math.js).
        variables: List of variable names.
        values: List of values corresponding to variables.

    Returns:
        List of residual values, or None if any evaluation fails or returns non-finite.
    """
    # Build scope dictionary for math.js
    scope = {}
    for var, val in zip(variables, values):
        scope[var] = val

    residuals: List[float] = []
    for expr in residual_exprs:
        try:
            try:
                result = window.math.evaluate(expr, scope)
            except Exception:
                # Brython cannot convert integer-valued JS numbers above 2**53
                # ("not a big int"), so let math.js hand the value back as text
                result = window.math.evaluate(f"string({expr})", scope)
            # Convert to Python float
            val = float(result)
            # Check for non-finite values
            if not _is_finite(val):
                return None
            residuals.append(val)
        except Exception:
            return None

    return residuals


def _is_finite(value: float) -> bool:
    """Check if a value is finite (not NaN or infinity)."""
    import math

    return math.isfinite(value)
