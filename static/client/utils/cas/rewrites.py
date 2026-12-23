"""The simplify, expand and factor tools: SymPy's rewrite, checked numerically."""

from __future__ import annotations

from typing import Optional

from utils.cas.closed_form_sums import ClosedFormSums
from utils.cas.partial_fractions import PartialFractions
from utils.cas.symbolic_checks import SymbolicChecks
from utils.cas.sympy_answers import error_text, no_answer_message, rejected_result_message, sympy_answer
from utils.cas.tool_input import symbolic_input


def simplify(expression: str) -> str:
    """Simplify a mathematical expression to its simplest form.

    Uses the server's SymPy engine for algebraic simplification.
    Combines like terms, factors, and reduces expressions. A sum written as the whole
    expression, summation(term, k, a, b), gets its closed form (ClosedFormSums.simplify).

    Args:
        expression (str): Mathematical expression to simplify

    Returns:
        str: Simplified expression as string or error message
    """
    summed = ClosedFormSums.simplify(expression)
    if summed is not None:
        return str(summed)
    return checked_rewrite("simplify", expression)


def expand(expression: str, variable: Optional[str] = None) -> str:
    """Expand a mathematical expression by distributing operations.

    Uses the server's SymPy engine for algebraic expansion.
    Expands products, powers, and nested expressions. With a variable, a ratio of
    polynomials in it is split into partial fractions instead (PartialFractions.expand).

    Args:
        expression (str): Mathematical expression to expand
        variable (str, optional): The variable of a rational function to split

    Returns:
        str: Expanded expression as string or error message
    """
    if isinstance(variable, str) and variable.strip():
        return str(PartialFractions.expand(expression, variable))
    return checked_rewrite("expand", expression)


def factor(expression: str) -> str:
    """Factor a mathematical expression into its factored form.

    Uses the server's SymPy engine to factor over the rationals: polynomials, common
    factors, and whole numbers into primes (360 is 2^3*3^2*5).

    Args:
        expression (str): Mathematical expression to factor

    Returns:
        str: Factored expression as string or error message
    """
    return checked_rewrite("factor", expression)


def checked_rewrite(operation: str, expression: str) -> str:
    """simplify/expand/factor of an expression by SymPy, refused when its values differ from the input's."""
    try:
        expression = symbolic_input(expression)
    except Exception as e:
        return str(error_text(e))
    answer = sympy_answer(operation, expression=expression)
    refusal = no_answer_message(answer, f"{operation}({expression})")
    if refusal is not None or answer is None:
        return refusal or ""
    result = answer["result"]
    if result is None:
        return f"Error: SymPy has no usable {operation} form of {expression}."
    if SymbolicChecks.equivalent(expression, result) is False:
        return str(rejected_result_message(f"{operation}({expression})", result))
    return str(result)
