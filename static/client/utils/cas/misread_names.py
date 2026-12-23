"""Names in a derivation that the engines do not read as the writer meant (check_steps).

math.js and SymPy read sinx, xy or x2 as one variable. These functions say which name of a
step that is, and what to write instead.
"""

from __future__ import annotations

import re
from typing import Any, Dict, FrozenSet, List, Optional, Protocol, Set, Tuple

_SINGLE_LETTER = re.compile(r"^[A-Za-zͰ-Ͽ]$")
_CONSTANTS = ("e", "pi")
# Longer names are never split into factors or calls
_MAX_SPLIT_LENGTH = 40
# Greek letters spelled out: one-letter variables
_GREEK_NAMES = frozenset(
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron rho sigma tau"
    " upsilon phi chi psi omega".split()
)
# A letter and digits, such as x2: x squared or 2x when x is a variable too
_INDEXED = re.compile(r"^([A-Za-z])(\d+)$")


def calculator_spellings() -> FrozenSet[str]:
    """The functions calculators apply without parentheses (sin, ln, sqrt): never a variable."""
    from expressions.expression_functions import CALCULATOR_SPELLINGS

    return frozenset(CALCULATOR_SPELLINGS)


def _function_spellings() -> FrozenSet[str]:
    """Every spelling of a function (sin, ln, sine, gamma, max)."""
    from expressions.expression_functions import BY_NAME, CALL_ALIASES, WORD_ALIASES

    names: Set[str] = set(BY_NAME) | set(calculator_spellings()) | set(CALL_ALIASES) | set(WORD_ALIASES)
    return frozenset(names)


def _callable_names() -> List[str]:
    """The calculator functions a name may be glued to (sinx, sinxy, sinxcosx, sechx), longest
    first."""
    from expressions.expression_functions import GLUED_CALL_NAMES

    return sorted(GLUED_CALL_NAMES, key=len, reverse=True)


def _pieces(name: str, letters: Set[str]) -> Optional[List[str]]:
    """name split into letters, e and pi (xye -> [x, y, e]), or None (also for a name longer
    than _MAX_SPLIT_LENGTH)."""
    if len(name) > _MAX_SPLIT_LENGTH:
        return None
    parts = sorted(letters | set(_CONSTANTS), key=len, reverse=True)
    # found[i]: the pieces of name[i:], or None; worked from the end, so it takes linear time
    found: Dict[int, Optional[List[str]]] = {len(name): []}
    for start in range(len(name) - 1, -1, -1):
        found[start] = None
        for part in parts:
            rest = found.get(start + len(part)) if name.startswith(part, start) else None
            if rest is not None:
                found[start] = [part] + rest
                break
    return found[0]


def _call_pieces(name: str, letters: Set[str]) -> Optional[List[str]]:
    """name split into glued calls and letters, with a call among them (sinxcosx ->
    [sin(x), cos(x)], xsinxcosx -> [x, sin(x), cos(x)]), or None (also for a name longer than
    _MAX_SPLIT_LENGTH). Worked from the end, so a failed split takes linear time."""
    if len(name) > _MAX_SPLIT_LENGTH:
        return None
    # found[i]: (pieces of name[i:], whether a call is among them), or None
    found: Dict[int, Optional[Tuple[List[str], bool]]] = {len(name): ([], False)}
    for start in range(len(name) - 1, -1, -1):
        found[start] = None
        for function in _callable_names():
            after = start + len(function)
            if name.startswith(function, start) and name[after : after + 1].isalpha():
                rest = found.get(after + 1)
                if rest is not None:
                    found[start] = ([f"{function}({name[after]})"] + rest[0], True)
                    break
        if found[start] is None and name[start] in letters:
            rest = found.get(start + 1)
            if rest is not None and rest[1]:
                found[start] = ([name[start]] + rest[0], True)
    result = found[0]
    return result[0] if result is not None and result[1] else None


class ReadStep(Protocol):
    """A step with its names read: variables, sorted; glued, the names in it that look like a
    glued call or constant (sinx, xe), as cas_text.Misspellings; bare, why a function in it
    has no parentheses (sin x), "" when none has."""

    variables: List[str]
    glued: List[Any]
    bare: str


def misspellings(text: str) -> List[Any]:
    """The calculator spellings in text (InequalitySolver.misspellings)."""
    from utils.cas.inequality_solver import InequalitySolver

    return list(InequalitySolver.misspellings(text))


def variables_in(text: str) -> List[str]:
    from utils.cas.symbolic_checks import SymbolicChecks

    return list(SymbolicChecks.expression_variables(text))


def misread_pair(previous: ReadStep, step: ReadStep) -> str:
    """Why the engines do not read a pair of steps as written, or "" when they do."""
    return previous.bare or step.bare or _misread_name(previous, step) or _misread_name(step, previous) or ""


def glued_names(previous: ReadStep, step: ReadStep) -> List[Any]:
    """The glued names of a pair, the calls first: their hint names the call (cost: write cos(t))."""
    return sorted(previous.glued + step.glued, key=lambda misspelling: not misspelling.call)


def glued_doubts(previous: ReadStep, step: ReadStep) -> List[Any]:
    """The glued names that may explain a difference: not ve when both steps have it, which is
    one factor however it is meant, unless v is there too."""
    letters = set(previous.variables) | set(step.variables)
    both = set(previous.variables) & set(step.variables)
    return [one for one in glued_names(previous, step) if one.name not in both or letters & set(one.name)]


def with_name_note(result: Dict[str, Any], called: List[Any]) -> Dict[str, Any]:
    """An equivalent result, with a note on the first glued call read as a variable (sinx)."""
    if not called:
        return result
    name, call = called[0].name, called[0].call
    note = f"{name} is read as one variable (for the function, write {call}); the steps agree either way"
    return dict(result, note=f"{result['note']}; {note}" if result.get("note") else note)


def lone_name(previous: ReadStep, step: ReadStep) -> Optional[str]:
    """A name of two letters or more, without "_", that one step has and the other has not
    and that is no function or Greek letter (exe, mx, sqrt2), or None."""
    for first, second in ((previous, step), (step, previous)):
        for name in first.variables:
            if name in second.variables or "_" in name or name in _GREEK_NAMES:
                continue
            if sum(character.isalpha() for character in name) >= 2 and name not in _function_spellings():
                return str(name)
    return None


def _misread_name(step: ReadStep, other: ReadStep) -> Optional[str]:
    """Why a name in step is not what the writer meant, or None.

    Misread, as math.js and SymPy read each of them as one variable: a calculator function
    read as a variable, another function name used as a variable (gamma, which neither
    engine reads as one), a function glued to more than one letter (sinxy, sinxcosx), and
    a name made of the other step's one-letter variables, e and pi (xy against x and y), x2
    beside x, and xy against yx. Names with "_" and longer names (costs, cos_theta,
    seconds) are variables.
    """
    others = set(other.variables)
    letters = {name for name in others | set(step.variables) if _SINGLE_LETTER.match(name)}
    glued = {misspelling.name for misspelling in step.glued if misspelling.call}
    for name in step.variables:
        if name in glued:
            continue  # the caller decides (sinx, xe, sqrt2)
        if name in calculator_spellings():
            return f"{name} is a function, but it is read as a variable here; write {name}(x) with parentheses"
        if name in _function_spellings():
            return f"{name} is the name of a function, which the engines cannot read as a variable; rename it"
        if len(name) < 2 or name in others or "_" in name:
            continue
        indexed = _INDEXED.match(name)
        if indexed is not None and indexed.group(1) in letters:
            letter, digits = indexed.groups()
            return f"{name} is read as one variable; write {letter}^{digits} or {digits}*{letter}"
        reordered = next((o for o in others if o != name and sorted(o) == sorted(name)), None)
        if reordered is not None and name.isalpha() and len(name) <= 4:
            return f"{name} and {reordered} are each read as one variable; write {'*'.join(name)}"
        hint = _glued_hint(name, letters)
        if hint is not None:
            return f"{name} is read as one variable; write {hint}"
        pieces = _pieces(name, {letter for letter in others if _SINGLE_LETTER.match(letter)})
        if pieces is None:
            continue
        factors = [piece for piece in pieces if piece not in _CONSTANTS]
        if len(factors) == len(pieces):
            return (
                f"{name} is read as one variable, but the other step has {' and '.join(factors)}; "
                f"write {'*'.join(pieces)}"
            )
        return f"{name} is read as one variable; write {'*'.join(pieces)}"
    return None


def _glued_hint(name: str, letters: Set[str]) -> Optional[str]:
    """sin(x*y) for sinxy, sin(x)*cos(x) for sinxcosx: a calculator function glued to more
    letters than the input pipeline splits; None for other names."""
    calls = _call_pieces(name, letters | {name[-1]})
    if calls is not None and len(calls) > 1:
        return "*".join(calls)
    for function in _callable_names():
        if name.startswith(function):
            pieces = _pieces(name[len(function) :], letters)
            if pieces and len(pieces) > 1 and not set(pieces) & set(_CONSTANTS):
                return f"{function}({'*'.join(pieces)})"
    return None
