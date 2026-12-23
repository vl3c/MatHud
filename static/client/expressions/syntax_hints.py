"""Says how to write an expression that Python could not parse, or that calls something that is no function."""

from __future__ import annotations

import re

from expressions.expression_functions import CALCULATOR_SPELLINGS

_COMPARISONS = ("==", "<=", ">=", "!=")
_OPERATORS = ("+", "-", "*", "/", "%", ",")
# Two operands with only a space between them
_SIDE_BY_SIDE = re.compile(r"[\w)\]]\s+[\w(\[]")
# A word and the word or number after it
_WORD_PAIR = re.compile(r"([^\W\d]\w*)\s+(\w+)")


def syntax_hint(expression: str) -> str:
    """One sentence on what to change in ``expression`` (Python form), or "" when nothing stands out."""
    text = expression.strip()
    if _has_equals_sign(text):
        return "An expression has no equals sign; give only the right-hand side, such as x^2 for y = x^2."
    opened, closed = text.count("("), text.count(")")
    if opened != closed:
        return f"The parentheses do not match: {opened} opened and {closed} closed."
    if text.endswith(_OPERATORS):
        return f"Something is missing after the last '{_last_operator(text)}'."
    return _missing_operator_hint(text)


def not_a_function_hint(name: str) -> str:
    """For a call of ``name``, or of a bracket or number when it is empty: Python reads "x(x+1)" as one."""
    called = f"'{name}'" if name else "A number or bracket"
    return f"{called} is not a function expressions may call. Write products with *, as in x*(x+1)."


def _has_equals_sign(text: str) -> bool:
    for comparison in _COMPARISONS:
        text = text.replace(comparison, " ")
    return "=" in text


def _last_operator(text: str) -> str:
    return "^" if text.endswith("**") else text[-1]


def _missing_operator_hint(text: str) -> str:
    for match in _WORD_PAIR.finditer(text):
        name, argument = match.groups()
        if name in CALCULATOR_SPELLINGS:
            return f"Write function arguments in parentheses, as in {name}({argument})."
    if _SIDE_BY_SIDE.search(text):
        return "Write products with *, as in x*sin(x)."
    return ""
