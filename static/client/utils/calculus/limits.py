"""The limit tool: SymPy's limit reconciled with a numeric estimate."""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Union

from utils.cas.symbolic_checks import LIMIT_AGREEMENT, SymbolicChecks
from utils.cas.sympy_answers import error_text, missing_answer_reason, sympy_answer
from utils.cas.tool_input import normalize_symbols, normalize_variable, symbolic_input

Number = Union[int, float]


def limit(expression: str, variable: str, value_to_approach: Union[Number, str]) -> str:
    """Calculate the limit of a mathematical expression.

    The symbolic limit comes from the server's SymPy engine, which checks both sides
    itself. Without it (unavailable, out of time, an input it refuses, or no single value)
    the expression's values on each side of the target answer (SymbolicChecks.limit_verdict):
    the value they settle on (marked as a numeric estimate), or that the limit does not
    exist when the sides differ or the values oscillate.

    Args:
        expression (str): Mathematical expression
        variable (str): Variable approaching the limit (e.g., "x")
        value_to_approach (str/float): Value or "inf"/"-inf" for infinity

    Returns:
        str: The limit ("Infinity"/"-Infinity" when it diverges), "The limit does not
        exist: ..." with the reason, or an error message.
    """
    try:
        expression, variable = symbolic_input(expression), normalize_variable(variable)
        target = _limit_target(value_to_approach)
    except Exception as e:
        return str(error_text(e))
    answer = sympy_answer("limit", expression=expression, variable=variable, target=target)
    symbolic = answer.get("result") if answer is not None else None
    reason = missing_answer_reason(answer, "SymPy found no single value")
    verdict = SymbolicChecks.limit_verdict(expression, variable, target)
    description = f"{expression} as {variable} -> {target}"
    return _reconciled_limit(symbolic, verdict, description, symbolic is not None, reason)


def _limit_target(value_to_approach: Union[Number, str]) -> str:
    """The limit target as SymPy and math.js read it: "Infinity", "-Infinity" or the value's text."""
    target = str(normalize_symbols(value_to_approach)).lower().replace(" ", "")
    if target in ("inf", "infinity", "+inf", "+infinity", "oo", "+oo"):
        return "Infinity"
    if target in ("-inf", "-infinity", "-oo"):
        return "-Infinity"
    return str(normalize_symbols(value_to_approach))


def _symbolic_limit_claim(symbolic: Optional[str]) -> Dict[str, Any]:
    """What a limit text claims: kind "value" (with value), "+inf", "-inf", "other" or "none".

    "none" covers no result and forms that are not one limit (e^Infinity, complex values).
    "other" is a result the numeric check cannot evaluate, such as one with a parameter.
    """
    if symbolic is None or "NaN" in symbolic:
        return {"kind": "none"}
    text = symbolic.strip()
    if text == "Infinity":
        return {"kind": "+inf"}
    if text == "-Infinity":
        return {"kind": "-inf"}
    if "Infinity" in text or re.search(r"(?<![A-Za-z_])i(?![A-Za-z_])", text):
        return {"kind": "none"}
    value = SymbolicChecks.numeric_value(text)
    return {"kind": "value", "value": value} if value is not None else {"kind": "other"}


def _reconciled_limit(
    symbolic: Optional[str],
    verdict: Dict[str, Any],
    description: str,
    trusted: bool = False,
    reason: str = "the symbolic engine gave no usable result",
) -> str:
    """The limit to report from the symbolic text and the numeric verdict (see limit()).

    A trusted symbolic result (SymPy's, which checks both sides itself) is kept whatever the
    samples say, since rounding noise can fool them; any other must agree with them. reason
    says why there is no symbolic result, for the numeric answer's note.
    """
    claim = _symbolic_limit_claim(symbolic)
    kind = verdict["kind"]
    side_note = _one_sided_note(verdict)
    if trusted and symbolic is not None and claim["kind"] != "none":
        return symbolic + (side_note if kind != "dne" else "")
    if kind == "dne":
        return f"The limit does not exist: {verdict['reason']}."
    if kind == "unclear":
        if claim["kind"] != "none" and symbolic is not None:
            return symbolic
        return (
            f"Error: The limit of {description} could not be computed: {reason}, "
            "and the expression's values do not settle numerically."
        )
    if kind in ("+inf", "-inf"):
        return ("Infinity" if kind == "+inf" else "-Infinity") + side_note
    value = verdict["value"]
    if claim["kind"] == "value" and abs(claim["value"] - value) <= LIMIT_AGREEMENT * max(1.0, abs(value)):
        return str(symbolic) + side_note
    if claim["kind"] != "none":
        reason = f"the symbolic result {symbolic} does not match the expression's values"
    return f"{value:.12g} (numeric estimate; {reason}){side_note}"


def _one_sided_note(verdict: Dict[str, Any]) -> str:
    """' (one-sided: ...)' when the expression is real on one side of the target only, else ''."""
    if not verdict.get("one_sided"):
        return ""
    side = verdict.get("side", "one side")
    return f" (one-sided: the expression is real only on the {side} of the point)"
