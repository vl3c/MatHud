"""The derive tool and the numeric derivative of a callable."""

from __future__ import annotations

import math
from typing import Any, Optional

from utils.cas.symbolic_checks import SymbolicChecks
from utils.cas.sympy_answers import error_text, no_answer_message, rejected_result_message, sympy_answer
from utils.cas.tool_input import normalize_variable, symbolic_input


def derivative(expression: str, variable: str) -> str:
    """Calculate the derivative of a mathematical expression.

    The server's SymPy engine differentiates; the result is checked against central
    differences (SymbolicChecks.derivative_matches) and refused when they disagree.

    Args:
        expression (str): Mathematical expression to differentiate
        variable (str): Variable to differentiate with respect to (e.g., "x")

    Returns:
        str: Derivative expression as string or error message
    """
    try:
        expression, variable = symbolic_input(expression), normalize_variable(variable)
    except Exception as e:
        return str(error_text(e))
    what = f"the derivative of {expression}"
    answer = sympy_answer("derive", expression=expression, variable=variable)
    refusal = no_answer_message(answer, what)
    if refusal is not None or answer is None:
        return refusal or ""
    derivative = answer["result"]
    if derivative is None:
        return f"Error: SymPy cannot differentiate {expression}."
    if SymbolicChecks.derivative_matches(expression, derivative, variable) is False:
        return str(rejected_result_message(what, str(derivative)))
    return str(derivative)


def numerical_derivative_at(
    func: Any,
    x: float,
    h: float = 1e-7,
) -> Optional[float]:
    """
    Calculate the numerical derivative of a function at a specific point.

    Uses the central difference method: f'(x) ≈ (f(x+h) - f(x-h)) / (2h)

    Args:
        func: Callable that takes a float and returns a float
        x: Point at which to calculate the derivative
        h: Relative step size for the finite difference (default: 1e-7);
            the actual step is h * max(1, |x|) so it stays resolvable at large |x|

    Returns:
        The derivative value, or None if calculation fails
    """
    try:
        step = h * max(1.0, abs(x))
        x_plus = x + step
        x_minus = x - step
        y_plus = func(x_plus)
        y_minus = func(x_minus)

        if not (math.isfinite(y_plus) and math.isfinite(y_minus)):
            return None

        # Divide by the actually representable step to avoid rounding bias
        derivative = (y_plus - y_minus) / (x_plus - x_minus)

        if not math.isfinite(derivative):
            return None

        return float(derivative)
    except Exception:
        return None
