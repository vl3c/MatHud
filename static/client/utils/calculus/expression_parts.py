"""Denominators and call arguments read from the text of an expression in x."""

from __future__ import annotations

import re
from typing import List, Optional

X_TOKEN_PATTERN = r"(?<![A-Za-z_])x(?![A-Za-z_])"


def _balanced_group(text: str, open_index: int) -> Optional[str]:
    """Return the contents of the parenthesized group starting at text[open_index] == '('."""
    depth = 0
    for index in range(open_index, len(text)):
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
            if depth == 0:
                return text[open_index + 1 : index]
    return None


def function_call_arguments(text: str, names: str) -> List[str]:
    """Return the full (balanced) argument text of every call to one of the '|'-separated names."""
    arguments = []
    for match in re.finditer(rf"\b(?:{names})\s*\(", text):
        group = _balanced_group(text, match.end() - 1)
        if group is not None:
            arguments.append(group)
    return arguments


def find_denominators(text: str) -> List[str]:
    """Return each denominator that depends on x: the group or token right after every '/'."""
    denominators = []
    for index, char in enumerate(text):
        if char != "/":
            continue
        rest = text[index + 1 :]
        start = index + 1 + (len(rest) - len(rest.lstrip()))
        if start < len(text) and text[start] == "(":
            denominator = _balanced_group(text, start)
        else:
            token_match = re.match(r"[A-Za-z_][A-Za-z_0-9.]*|\d*\.?\d+", text[start:])
            denominator = token_match.group(0) if token_match else None
            if denominator is not None and text[start + len(denominator) : start + len(denominator) + 1] == "(":
                call_arguments = _balanced_group(text, start + len(denominator))
                denominator = None if call_arguments is None else f"{denominator}({call_arguments})"
        if denominator and re.search(X_TOKEN_PATTERN, denominator):
            denominators.append(denominator)
    return denominators
