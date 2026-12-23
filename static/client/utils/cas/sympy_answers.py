"""Asking the server's SymPy and the messages for an answer that is missing or fails its check."""

from __future__ import annotations

from typing import Any, Dict, Optional, cast

from utils.cas.sympy_client import SympyClient


def error_text(error: Exception) -> str:
    """'Error: <message>' for an exception, adding a JavaScript error's message when it says more."""
    message = str(error)
    js_message = getattr(error, "message", None)
    if isinstance(js_message, str) and js_message and js_message not in message:
        message = f"{message} {js_message}"
    return f"Error: {message}"


def sympy_answer(operation: str, **args: Optional[str]) -> Optional[Dict[str, Any]]:
    """The server's SymPy answer (SympyClient.answer): None when SymPy is unavailable,
    {"error": ...} for an input it refuses, {"result": None, "timeout": True}, or {"result": ...}."""
    return cast(Optional[Dict[str, Any]], SympyClient.answer(operation, **args))


# The server's SymPy worker is stopped after this many seconds (server/sympy_engine.py).
SYMPY_TIME_LIMIT_S = 6


def no_answer_message(answer: Optional[Dict[str, Any]], what: str) -> Optional[str]:
    """The error for an answer without a result: SymPy unavailable, a refused input or a
    timeout; None when SymPy answered (its result may still be None)."""
    if answer is None:
        return f"Error: {what} needs SymPy, and {SympyClient.unavailable_reason()}."
    if "error" in answer:
        return f"Error: {answer['error']}"
    if answer.get("timeout"):
        return (
            f"Error: SymPy ran out of time ({SYMPY_TIME_LIMIT_S} s) computing {what}; "
            "the expression is probably too large."
        )
    return None


def missing_answer_reason(answer: Optional[Dict[str, Any]], no_result: str) -> str:
    """Why SymPy gave no result, as a clause for a numeric answer's note."""
    if answer is None:
        return str(SympyClient.unavailable_reason())
    if "error" in answer:
        return f"SymPy cannot read it ({str(answer['error']).rstrip('.')})"
    if answer.get("timeout"):
        return "SymPy ran out of time"
    return no_result


def rejected_result_message(what: str, result: str) -> str:
    """Error text for a symbolic result the numeric check showed to be wrong."""
    return (
        f"Error: The symbolic engine returned {result} for {what}, but a numeric check shows it is wrong, "
        "so no symbolic result is given."
    )
