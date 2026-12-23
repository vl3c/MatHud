"""The notation of the expressions in a saved canvas state, and older states read into it.

A state says which notation its expressions are in (``NOTATION_KEY``). States without it were
saved when ``log(x)`` was the natural logarithm. Today it is the logarithm to base 10 and
``ln(x)`` the natural one, so ``in_current_notation`` writes their ``log(x)`` as ``ln(x)`` and
every drawing keeps its shape.

Pure Python (no browser imports), so server-side pytest covers it.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, FrozenSet, Tuple

from expressions.expression_functions import TOKEN_PATTERN, argument_count, with_natural_log

NOTATION_KEY = "notation"
# 2: log(x) is the logarithm to base 10 (states without a notation: natural)
CURRENT_NOTATION = 2

CONVERSION_NOTE = "It was saved when log(x) meant the natural logarithm, so its log(x) is now written ln(x); the drawing is unchanged."

# The args that hold an expression, by the list they are saved in ("pieces" holds one per piece).
# server_tests/test_saved_notation.py checks that every drawable's are here.
EXPRESSION_ARGS: Dict[str, Tuple[str, ...]] = {
    "Points": ("x_expression", "y_expression"),
    "Circles": ("radius_expression",),
    "Functions": ("function_string",),
    "PiecewiseFunctions": ("pieces",),
    "ParametricFunctions": ("x_expression", "y_expression"),
    "PolarFunctions": ("r_expression",),
    "ImplicitCurves": ("equation",),
    "InequalityColoredAreas": ("inequality",),
    "SequencePlots": ("expression",),
    "CobwebPlots": ("function",),
}
# The words of the user, which may hold the name of a circle but do not refer to it
_FREE_TEXTS: FrozenSet[str] = frozenset(("Labels", "computations"))


def with_notation(state: Dict[str, Any]) -> Dict[str, Any]:
    """The state marked as written in the current notation."""
    return {**state, NOTATION_KEY: CURRENT_NOTATION}


def in_current_notation(state: Dict[str, Any]) -> Dict[str, Any]:
    """The state with its expressions in the current notation: itself, or a converted copy."""
    if state.get(NOTATION_KEY) is not None:
        return state
    converted = {bucket: _converted_bucket(bucket, items) for bucket, items in state.items()}
    return _with_circles_renamed(converted)


def conversion_note(state: Dict[str, Any]) -> str:
    """What to tell the user about a state just restored: CONVERSION_NOTE, or "" when nothing changed."""
    return "" if in_current_notation(state) == state else CONVERSION_NOTE


def _converted_bucket(bucket: str, items: Any) -> Any:
    if bucket == "computations":
        return _map_texts(items, _converted_text)
    keys = EXPRESSION_ARGS.get(bucket)
    if keys is None or not isinstance(items, list):
        return items
    return [_converted_item(item, keys) for item in items]


def _converted_item(item: Any, keys: Tuple[str, ...]) -> Any:
    args = item.get("args") if isinstance(item, dict) else None
    if not isinstance(args, dict):
        return item
    changed = {key: _map_texts(args[key], _converted_text) for key in keys if key in args}
    return {**item, "args": {**args, **changed}}


def _converted_text(text: str) -> str:
    """log(x) as ln(x), and ln(x, b) as log(x, b): ln was another name of log, and took a base too."""
    natural = with_natural_log(text)

    def with_base(match: re.Match[str]) -> str:
        based = match.group(0) == "ln" and natural[match.end() : match.end() + 1] == "("
        return "log" if based and argument_count(natural, match.end()) == 2 else match.group(0)

    converted: str = TOKEN_PATTERN.sub(with_base, natural)
    return converted


def _with_circles_renamed(state: Dict[str, Any]) -> Dict[str, Any]:
    """The state with the circles that are named after their radius, A(log(b)), named after the
    converted one, A(ln(b)), also where arcs and colored areas refer to them."""
    renamed: Dict[str, str] = {}
    circles = state.get("Circles")
    for circle in circles if isinstance(circles, list) else []:
        args = circle.get("args") if isinstance(circle, dict) else None
        name = circle.get("name") if isinstance(circle, dict) else None
        if isinstance(args, dict) and args.get("radius_expression") and isinstance(name, str):
            new_name = _converted_text(name)
            if new_name != name:
                renamed[name] = new_name
    if not renamed:
        return state

    def rename(text: str) -> str:
        for name in sorted(renamed, key=len, reverse=True):  # A(log(b))_2 before A(log(b))
            text = text.replace(name, renamed[name])
        return text

    return {bucket: items if bucket in _FREE_TEXTS else _map_texts(items, rename) for bucket, items in state.items()}


def _map_texts(value: Any, change: Callable[[str], str]) -> Any:
    """value with change applied to every text in it, dict keys excepted."""
    if isinstance(value, str):
        return change(value)
    if isinstance(value, list):
        return [_map_texts(one, change) for one in value]
    if isinstance(value, dict):
        return {key: _map_texts(one, change) for key, one in value.items()}
    return value
