"""Expressions and variable names given to the symbolic tools, rewritten for SymPy and math.js."""

from __future__ import annotations

from typing import Any

from expressions.expression_validator import ExpressionValidator

# Bounds read as Infinity, in any case and after an optional sign
_INFINITY_SPELLINGS = ("infinity", "inf", "infty", "infinite", "oo", "∞")


def normalize_symbols(value: Any) -> Any:
    """Rewrite Unicode math notation (π, x², ×, −, ≤, ∞, ...) in a raw expression for SymPy or math.js.

    For expressions that do not pass through ExpressionValidator.fix_math_expression;
    ASCII strings and non-string values are returned unchanged.
    """
    if not isinstance(value, str):
        return value
    return ExpressionValidator.normalize_unicode_math(value)


def normalize_bound(value: Any) -> Any:
    """An integral, sum or limit bound: like normalize_symbols, with every spelling of infinity as Infinity."""
    if not isinstance(value, str):
        return value
    text = str(normalize_symbols(value)).strip()
    sign, body = (text[0], text[1:].strip()) if text[:1] in ("+", "-") else ("", text)
    if body.lower() in _INFINITY_SPELLINGS:
        return "-Infinity" if sign == "-" else "Infinity"
    return text


def normalize_variable(value: Any) -> Any:
    """Rewrite a variable name argument (ϕ -> φ) with character replacements only.

    A variable is one name, so it is never split into factors: "Δx" stays "Δx".
    Non-string values are returned unchanged.
    """
    if not isinstance(value, str):
        return value
    return ExpressionValidator.normalize_unicode_name(value)


def cas_input(expression: Any) -> Any:
    """An expression for SymPy and math.js: Unicode notation normalized, sin^2(x) read as
    sin(x)^2 (as the evaluator and plots do). Both engines read ln, log (base 10), sgn, log2 and log(a, b)."""
    if not isinstance(expression, str):
        return expression
    normalized = normalize_symbols(expression)
    return ExpressionValidator.convert_caret_function_powers(normalized)


def symbolic_input(expression: Any) -> str:
    """An expression for the symbolic tools (derive, integrate, limit, simplify, expand,
    factor), read as solve reads it (InequalitySolver.prepared: |x| bars as abs, x(x+2) and
    (x-1)(x+2) as products), with n! as factorial(n).

    Raises:
        ValueError: when it is not text.
    """
    from utils.cas.inequality_solver import InequalitySolver

    return str(InequalitySolver.prepared(ExpressionValidator._replace_factorials(str(expression))))
