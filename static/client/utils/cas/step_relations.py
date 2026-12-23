"""One step of a derivation read as equations and inequalities (check_steps).

parse_step turns "x = 2 or x = -1", "0 < x and x < 3", "1 < 2x+1 <= 5", "x + 3 = ±2",
"no solution" and the like into a statement: Relation objects joined by Group objects. A
step without a relation sign is an expression, and gives None.

The syntax is strict. A list of roots with commas, "x = 2 or 3", "+-2", a chain a = b = c
and interval notation are refused with the form to write, never guessed.

Pure Python (no browser imports), so server-side pytest covers it.
"""

from __future__ import annotations

import re
from typing import Callable, List, NamedTuple, Optional, Sequence, Tuple, Union

from utils.cas.cas_text import find_closing_parenthesis

# The characters rewritten before anything else; the sides keep their other notation
_SYMBOLS = {"≤": "<=", "⩽": "<=", "≥": ">=", "⩾": ">=", "≠": "!=", "−": "-", "∨": " or ", "∧": " and "}
_SIGN = re.compile(r"!=|<=|>=|=<|=>|==|<|>|=|≈")
_WORD = re.compile(r"[()\[\]{}]|[A-Za-z_][A-Za-z_0-9]*")
_NO_SOLUTION = ("no solution", "no solutions", "no real solution", "no real solutions")
_ALL_REALS = ("all real numbers", "all reals")
_MEMBERSHIP = re.compile(r"∈|(?<![A-Za-z_0-9])in(?![A-Za-z_0-9])")
_FLIPPED = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "=": "=", "!=": "!="}


class Relation(NamedTuple):
    """An equation, an inequality or a chain of two inequality signs.

    Attributes:
        parts: the expressions between the signs.
        signs: "=", "!=", "<", "<=", ">" or ">=", one fewer than the parts.
        rounded: True when the sign was written ≈ (read as "=").
    """

    parts: Tuple[str, ...]
    signs: Tuple[str, ...]
    rounded: bool = False


class Group(NamedTuple):
    """Statements joined by "or" or "and". An empty "or" never holds (no solution), an empty
    "and" always does (all real numbers)."""

    word: str
    parts: Tuple["Statement", ...]


Statement = Union[Relation, Group]


def parse_step(text: str) -> Optional[Statement]:
    """The statement a step makes, or None when it is an expression.

    Raises:
        ValueError: when it is a relation written another way than the ones above, naming the
            form to write.
    """
    normalized = text
    for symbol, replacement in _SYMBOLS.items():
        normalized = normalized.replace(symbol, replacement)
    normalized = normalized.strip()
    phrase = " ".join(normalized.lower().rstrip(".").split())
    if phrase in _NO_SOLUTION:
        return Group("or", ())
    if phrase in _ALL_REALS:
        return Group("and", ())
    if _MEMBERSHIP.search(normalized):
        raise ValueError("write a solution set as inequalities, such as x < 1 or x > 3, not with 'in' or ∈")
    if _SIGN.search(normalized) is None:
        return None
    return _statement(normalized)


def _statement(text: str) -> Statement:
    text = text.strip()
    for word in ("or", "and"):
        pieces = _split_at_word(text, word)
        if len(pieces) > 1:
            return Group(word, tuple(_part(piece, word) for piece in pieces))
    if text[:1] == "(" and find_closing_parenthesis(text, 0) == len(text) - 1 and _SIGN.search(text):
        return _statement(text[1:-1])  # (0 < x and x < 1) or x = 3
    return _relation(text)


def _part(piece: str, word: str) -> Statement:
    """One statement of a group."""
    if not piece.strip():
        raise ValueError(f"an equation or inequality is missing beside '{word}'")
    if _SIGN.search(piece) is None:
        raise ValueError(
            f"'{piece.strip()}' beside '{word}' is no equation or inequality; write each one in full, "
            "as in x = 2 or x = 3"
        )
    return _statement(piece)


def _split_at_word(text: str, word: str) -> List[str]:
    """text split at the word (any case) outside brackets."""
    pieces: List[str] = []
    depth = 0
    start = 0
    for match in _WORD.finditer(text):
        token = match.group(0)
        if token in "([{":
            depth += 1
        elif token in ")]}":
            depth -= 1
        elif depth == 0 and token.lower() == word:
            pieces.append(text[start : match.start()])
            start = match.end()
    pieces.append(text[start:])
    return pieces


def _relation(text: str) -> Statement:
    """The relation in text, or the two alternatives of a ±."""
    _refuse_unclear(text)
    signs: List[str] = []
    parts: List[str] = []
    rounded = False
    start = 0
    for match in _SIGN.finditer(text):
        sign = match.group(0)
        if sign == "=>":
            raise ValueError("'=>' is unclear; write >= for greater or equal, or two separate steps for 'implies'")
        rounded = rounded or sign == "≈"
        signs.append({"=<": "<=", "==": "=", "≈": "="}.get(sign, sign))
        parts.append(text[start : match.start()].strip())
        start = match.end()
    parts.append(text[start:].strip())
    if any(not part for part in parts):
        raise ValueError(f"an expression is missing on one side of {signs[0]} in {text}")
    if any(part.count("(") != part.count(")") for part in parts):
        raise ValueError(f"a sign stands inside parentheses, or a parenthesis is missing, in {text}")
    if len(signs) > 1 and ("=" in signs or "!=" in signs):
        raise ValueError(
            f"{text} has more than one sign; write one equation per step (x = 6/2 and x = 3 as two steps), "
            "and a chain of expressions a = b = c as the steps a, b, c"
        )
    if len(signs) > 2 or len({sign[0] for sign in signs}) > 1:
        raise ValueError("a chain of inequalities has two signs pointing the same way, as in 1 < 2x+1 <= 5")
    if "±" in text or "∓" in text:
        return _alternatives(text, parts, signs, rounded)
    return Relation(tuple(parts), tuple(signs), rounded)


def _refuse_unclear(text: str) -> None:
    if _has_top_level(text, ",;"):
        raise ValueError(
            "write alternatives with 'or' (x = 2 or x = 3) and conditions that hold together with 'and', not with commas"
        )
    compact = text.replace(" ", "")
    if "+/-" in compact or "+-" in text or "-+" in text:
        raise ValueError("'+-' is unclear; write ± for both signs (x = ±2), or -2 for the negative number")


def _alternatives(text: str, parts: Sequence[str], signs: Sequence[str], rounded: bool) -> Statement:
    """x = 3 ± 2 as x = 3 + 2 or x = 3 - 2 (∓ takes the other sign)."""
    if tuple(signs) != ("=",):
        raise ValueError("± is read in equations only; write -3 < x < 3, or x < -3 or x > 3")
    if text.count("±") > 1 or text.count("∓") > 1:
        raise ValueError("more than one ± is unclear; write the alternatives out with 'or'")
    upper = tuple(part.replace("±", "+").replace("∓", "-") for part in parts)
    lower = tuple(part.replace("±", "-").replace("∓", "+") for part in parts)
    return Group("or", (Relation(upper, ("=",), rounded), Relation(lower, ("=",), rounded)))


def _has_top_level(text: str, characters: str) -> bool:
    depth = 0
    for character in text:
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
        elif depth == 0 and character in characters:
            return True
    return False


# ----- working on statements --------------------------------------------------------------


def relations_of(statement: Statement) -> List[Relation]:
    """The relations of a statement, in order."""
    if isinstance(statement, Relation):
        return [statement]
    found: List[Relation] = []
    for part in statement.parts:
        found.extend(relations_of(part))
    return found


def with_parts(statement: Statement, change: Callable[[str], str]) -> Statement:
    """The statement with change applied to every expression in it."""
    if isinstance(statement, Relation):
        return Relation(tuple(change(part) for part in statement.parts), statement.signs, statement.rounded)
    return Group(statement.word, tuple(with_parts(part, change) for part in statement.parts))


def with_signs_turned(statement: Statement) -> Statement:
    """The statement with every inequality sign pointing the other way."""
    if isinstance(statement, Relation):
        return Relation(statement.parts, tuple(_FLIPPED[sign] for sign in statement.signs), statement.rounded)
    return Group(statement.word, tuple(with_signs_turned(part) for part in statement.parts))


def isolated(relation: Relation, names_in: Callable[[str], Sequence[str]]) -> Optional[Tuple[str, str, str]]:
    """(name, sign, other side) when a single name stands alone on one side of a relation with
    one sign and is absent from the other (2 > x gives ("x", "<", "2")), else None."""
    if len(relation.signs) != 1:
        return None
    left, right = relation.parts
    for alone, other, sign in ((left, right, relation.signs[0]), (right, left, _FLIPPED[relation.signs[0]])):
        name = alone.strip()
        while name.startswith("(") and find_closing_parenthesis(name, 0) == len(name) - 1:
            name = name[1:-1].strip()
        if list(names_in(name)) == [name] and name not in names_in(other):
            return name, sign, other
    return None
