"""Coefficients and numeric roots of a polynomial, read from math.js's parse tree."""

from __future__ import annotations

import math
import re
from typing import Any, List, Optional, Sequence

from browser import window

from expressions.expression_functions import rename_for_mathjs
from expressions.expression_validator import ExpressionValidator
from utils.algebra.polynomials import coefficients as tree_coefficients
from utils.cas.cas_numeric import polynomial_roots
from utils.cas.symbolic_checks import SAMPLE_POINTS, SymbolicChecks


def equation_difference(sides: Sequence[str]) -> str:
    """lhs - rhs as one expression (lhs alone when there is no '=')."""
    return f"({sides[0]})-({sides[1]})" if len(sides) == 2 else str(sides[0])


# A polynomial's roots are found numerically up to this degree.
_MAX_NUMERIC_POLYNOMIAL_DEGREE = 40


def polynomial_root_values(sides: Sequence[str], variable: str) -> Optional[List[complex]]:
    """The distinct roots of a polynomial equation with numeric coefficients, found numerically; else None."""
    coefficients = _polynomial_coefficients(equation_difference(sides), variable)
    if coefficients is None or not 1 <= len(coefficients) - 1 <= _MAX_NUMERIC_POLYNOMIAL_DEGREE:
        return None
    distinct: List[complex] = []
    for root in polynomial_roots(coefficients):
        if not any(abs(root - other) <= 1e-9 * max(1.0, abs(root)) for other in distinct):
            distinct.append(root)
    return distinct


def _polynomial_coefficients(expression: str, variable: str) -> Optional[List[float]]:
    """[c0, c1, ...] when the expression is a polynomial in variable with numeric coefficients, else None.

    Read from math.js's parse tree by utils.algebra.polynomials (exact arithmetic, no server), and
    confirmed by comparing the polynomial's values with the expression's at sample points.
    """
    try:
        tree = _math_tree(expression, variable)
    except Exception:
        return None
    values: Optional[List[float]] = tree_coefficients(tree)
    if values is None:
        return None
    function = SymbolicChecks.real_function(expression, variable)
    if function is None:
        return None
    for point in SAMPLE_POINTS[:3]:
        expected = function(point)
        actual = sum(c * point**k for k, c in enumerate(values))
        if expected is None or not math.isfinite(expected) or abs(expected - actual) > 1e-6 * max(1.0, abs(expected)):
            return None
    return values


_OPERATOR_NODES = ("add", "subtract", "multiply", "divide", "pow", "unaryMinus", "unaryPlus")


def _math_tree(expression: str, variable: str) -> Any:
    """math.js's parse tree of expression as the tuples utils.algebra.polynomials reads: a part
    without the variable is ("const", value) when math.js evaluates it to a finite real.

    Raises:
        Exception: what math.js raises when it cannot parse the expression.
    """
    pattern = re.compile(rf"(?<![A-Za-z_0-9.]){re.escape(variable)}(?![A-Za-z_0-9])")
    root = window.math.parse(rename_for_mathjs(ExpressionValidator.fix_math_expression(str(expression))))

    def constant(node: Any) -> Any:
        try:
            value = node.evaluate()
        except Exception:
            return ("other",)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return ("other",)
        return ("const", float(value))

    def convert(node: Any) -> Any:
        kind = str(node.type)
        if kind == "ParenthesisNode":
            return convert(node.content)
        if kind == "ConstantNode":
            # the literal's text: Brython cannot convert a JavaScript number such as 1e20 to an int
            text = str(node.toString())
            numeric = bool(text) and text[0] in "0123456789." and all(char in "0123456789.eE+-" for char in text)
            return ("num", text) if numeric else ("other",)
        if kind == "SymbolNode" and str(node.name) == variable:
            return ("var",)
        if kind == "OperatorNode" and str(node.fn) in _OPERATOR_NODES:
            return ("op", str(node.fn), [convert(argument) for argument in node.args])
        if pattern.search(str(node.toString())):
            return ("other",)
        return constant(node)

    return convert(root)
