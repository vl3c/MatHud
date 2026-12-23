"""Whether a step differs from the one before only because its numbers are rounded (check_steps).

1/r = 10/21 to 1/r = 0.476 changes the solution, but 0.476 stands for any number from 0.4755
to 0.4765. So a solution of the step before explains a step when putting other numbers
within half a unit in the last place for its new ones makes lhs = rhs there.

One new number is easy: the solution says which number it stands for. Of several (1/f = 0.05
+ 0.037), each is first matched with a constant part of the steps before (constant_parts):
one that equals a part is exact, one that rounds a part stands for it, and only a number left
over may move. With more than one left over the numbers could hide a slip in the last digit,
and the step is only likely to be rounded.

A whole number is rounded only after ≈ or when it has three digits or more (687 for 686.7).
With = a rounded one of two digits (36), or zeros at the end that are rounded places (99800
for 99768), are likely, no more.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

from utils.cas.constant_parts import constant_parts, roots_and_logs
from utils.cas.real_sets import Piece
from utils.cas.relation_readings import same_breakpoint
from utils.cas.step_relations import Relation, Statement, relations_of

# A number, or a name (so that the 2 of x2 is no number)
_NUMBER_OR_NAME = re.compile(r"[^\W\d]\w*|(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")
ROUNDED = "rounded"
CUT_OFF = "cut off"
LIKELY = "likely"
# The power of ten after the 3 of 3*10^8 or 3*(10)^(-8)
_TIMES_POWER_OF_TEN = re.compile(r"\s*\*\s*\(?\s*10\s*\)?\s*\^")
# What a degree sign becomes: 37° is 37*pi/180
_DEGREES = re.compile(r"\*?\s*\(?\s*pi\s*/\s*180\s*\)?")
# The power of ten at the end of a side: 3.2*10^5
_POWER_OF_TEN = re.compile(r"(?<=[\d.)])\s*\*\s*\(?\s*10\s*\)?\s*\^\s*[-+(\s]*\d+[\s)]*$")
_CALL = re.compile(r"[A-Za-z_]\w*\s*\(")
# Up to this far (in half units, plus a little for floats) a number is rounded
_HALF = 1.0 + 1e-6


class Rounding(NamedTuple):
    """kind: ROUNDED, CUT_OFF for 0.66 written for 2/3, or LIKELY for 99800 written with = for
    99768. ends: (exact, written) pairs."""

    kind: str
    ends: List[Tuple[float, float]]

    def moved(self, piece: Piece) -> Piece:
        """A piece of the exact set with its ends as the step writes them."""
        return Piece(self._written(piece.lower), self._written(piece.upper), piece.lower_closed, piece.upper_closed)

    def _written(self, end: float) -> float:
        for exact, written in self.ends:
            if end == exact or same_breakpoint(end, exact):
                return written
        return end


def rounding_between(
    exact: Sequence[Piece], written: Sequence[Piece], earlier: Sequence[Statement], step: Statement, variable: str
) -> Optional[Rounding]:
    """How rounding turns the set exact into the set written of step, or None when it does not:
    the intervals pair up, and each pair of ends is one point or explained by the numbers of
    step that the earlier steps do not have."""
    if not exact or len(exact) != len(written):
        return None
    kind = ROUNDED
    ends: List[Tuple[float, float]] = []
    before: Optional[_Earlier] = None
    for one, other in zip(exact, written):
        if (one.lower_closed, one.upper_closed) != (other.lower_closed, other.upper_closed):
            return None
        for true_end, written_end in ((one.lower, other.lower), (one.upper, other.upper)):
            if true_end == written_end or same_breakpoint(true_end, written_end):
                continue
            if abs(true_end) == float("inf") or abs(written_end) == float("inf"):
                return None
            if before is None:
                before = _Earlier.of(earlier, variable)
            found = _explained(true_end, written_end, step, before, variable)
            if found is None or (found == CUT_OFF and abs(written_end) > abs(true_end)):
                return None
            kind = found if found != ROUNDED else kind
            ends.append((true_end, written_end))
    return Rounding(kind, ends) if ends else None


class _Earlier(NamedTuple):
    """What the numbers of a step can stand for: the constant parts of each step before, the
    last one first, then of all of them, then with their roots and logarithms. whole: those
    steps have whole numbers only, and neither divide nor call a function."""

    parts: List[Set[float]]
    whole: bool

    @staticmethod
    def of(statements: Sequence[Statement], variable: str) -> "_Earlier":
        parts = [_constant_parts(statement, variable) for statement in reversed(statements)]
        everything: Set[float] = set()
        for one in parts:
            everything |= one
        texts = [part for statement in statements for relation in relations_of(statement) for part in relation.parts]
        whole = not any("/" in text or "." in text or _CALL.search(text) or "pi" in text for text in texts)
        return _Earlier(parts + [everything, everything | roots_and_logs(everything)], whole)


def _constant_parts(statement: Statement, variable: str) -> Set[float]:
    """The constant parts of the sides, and of what stands in a call: ln(2.5*x)."""
    from utils.algebra import polynomial_roots
    from utils.cas.inequality_solver import _closing_parenthesis

    texts: Set[str] = set()
    for relation in relations_of(statement):
        for part in relation.parts:
            texts.add(part)
            for call in _CALL.finditer(part):
                texts.add(part[call.end() : _closing_parenthesis(part, call.end() - 1)])
    found: Set[float] = set()
    for text in texts:
        try:
            found |= constant_parts(polynomial_roots._math_tree(text, variable))
        except Exception:
            continue  # a call of two arguments, or text math.js cannot read alone
        if _DEGREES.search(text) and "180" not in _DEGREES.sub("", text):
            found.discard(180.0)
    return found


def _explained(point: float, written: float, step: Statement, before: _Earlier, variable: str) -> Optional[str]:
    """How rounding explains point at a relation of step that holds at written: ROUNDED, CUT_OFF
    when a new number is up to one unit off (or a 5 was rounded down), or LIKELY when only ≈
    would tell."""
    found: List[str] = []
    for relation in relations_of(step):
        for index in range(len(relation.signs)):
            pair = _Pair(relation, index, before, variable)
            if not pair.holds(written, point):
                continue
            kind = pair.explained(point)
            if kind == ROUNDED:
                return ROUNDED
            if kind is not None:
                found.append(kind)
    return found[0] if found else None


class _Number(NamedTuple):
    """A number of a step: where its text stands, its value, half a unit in its last place, and
    whether a power of ten follows it (the 3.2 of 3.2*10^5). matched: it is only taken as
    rounded when it rounds a constant part."""

    start: int
    end: int
    value: float
    half: float
    mantissa: bool
    matched: bool


class _Pair:
    """Two neighbouring sides of a relation, as lhs - rhs, whose new numbers may be rounded."""

    def __init__(self, relation: Relation, index: int, before: _Earlier, variable: str) -> None:
        sides = relation.parts[index : index + 2]
        self._text = f"({sides[0]})-({sides[1]})"
        self._before = before
        self._variable = variable
        self._rounded = relation.rounded
        # the number of x = 36, x = -36, x = 36° and 1/x = 0.028, which stands for a whole side
        self._alone = {_POWER_OF_TEN.sub("", _DEGREES.sub("", side)).strip("()+- ") for side in sides}

    def _difference(self, text: str, at: float) -> Optional[float]:
        from utils.cas.symbolic_checks import SymbolicChecks

        function = SymbolicChecks.real_function(text, self._variable)
        return function(at) if function is not None else None

    def holds(self, written: float, point: float) -> bool:
        """Whether written, and not point, is a root of lhs - rhs."""
        centre, at_written = self._difference(self._text, point), self._difference(self._text, written)
        return centre is not None and at_written is not None and abs(at_written) <= 1e-3 * abs(centre)

    def explained(self, point: float) -> Optional[str]:
        """How rounding explains that lhs = rhs should hold at point."""
        numbers = self._numbers(self._rounded)
        distance: Optional[float] = None
        left = 0
        for parts in self._before.parts:
            distance, left = self._distance(point, numbers, parts)
            # with several left over, only against all the parts: one step alone may lack ln(2)
            sure = left < 2 or (self._rounded and parts in self._before.parts[-2:])
            if distance is not None and distance <= _HALF and sure:
                return ROUNDED
        cut_off = CUT_OFF if distance is not None and distance < 2.0 - 1e-6 and left < 2 else None
        if (
            distance is not None
            and distance <= _HALF
            and left > 1
            and not (self._before.whole and self._all_whole(numbers))
        ):
            return LIKELY
        if self._rounded:
            return cut_off
        numbers = self._numbers(True)
        for parts in self._before.parts:
            distance, left = self._distance(point, numbers, parts)
            if distance is not None and distance <= _HALF and left < 2:
                return LIKELY
        return cut_off

    def _distance(self, point: float, numbers: Sequence[_Number], parts: Set[float]) -> Tuple[Optional[float], int]:
        """(how far lhs - rhs is from 0 at point, in units of what moving the numbers left over
        by half a unit changes it; how many are left over). With several left over, a distance
        of just 1, a slip of one unit in one of them, is none."""
        stands_for: Dict[int, float] = {}
        left: List[_Number] = []
        for number in numbers:
            part = self._part(number, parts)
            if part is None:
                if not number.matched:
                    left.append(number)
            elif part != number.value:
                stands_for[number.start] = part
        centre = self._difference(self._with(numbers, stands_for), point)
        if centre is None:
            return None, 0
        if not left:
            before = self._difference(self._text, point) or 0.0
            if stands_for and abs(centre) <= 1e-6 * abs(before):
                return 0.0, 0
            # they stand for other numbers than the ones found
            left = [number for number in numbers if number.start in stands_for]
            stands_for, centre = {}, before
        if len(left) > 1:
            # what a step before has is copied, not rounded: the 3 of 3 ± 2.42
            everything = self._before.parts[-2]
            new = [number for number in left if number.value not in everything]
            left = new or [one for one in left if self._text[one.start : one.end] in self._alone] or left
        total = 0.0
        rounded_down = False
        for number in left:
            changed = [
                self._difference(
                    self._with(numbers, {**stands_for, number.start: number.value + side * number.half}), point
                )
                for side in (-1, 1)
            ]
            total += max([abs(one - centre) for one in changed if one is not None] or [0.0])
            rounded_down = changed[1] is not None and abs(changed[1]) <= 1e-6 * abs(centre)
        if total <= 0:
            return None, len(left)
        distance = abs(centre) / total
        if len(left) > 1 and abs(distance - 1.0) <= 1e-6:
            return None, len(left)
        return distance + (1e-5 if rounded_down else 0.0), len(left)

    def _part(self, number: _Number, parts: Set[float]) -> Optional[float]:
        """The constant part of an earlier step that number stands for: itself when it is one,
        the nearest it rounds, or None. The number alone on a side is what the step works out."""
        if self._text[number.start : number.end] in self._alone:
            return None
        nearest: Optional[float] = None
        for part in parts:
            value = part / 10.0 ** math.floor(math.log10(part)) if number.mantissa else part
            off = value - number.value
            if abs(off) <= 1e-12 * number.value:
                return number.value
            if -number.half * _HALF <= off < number.half * (1 - 1e-9):
                if nearest is None or abs(off) < abs(nearest - number.value):
                    nearest = value
        return nearest

    def _with(self, numbers: Sequence[_Number], values: Dict[int, float]) -> str:
        """lhs - rhs with other values for some of the numbers."""
        pieces: List[str] = []
        end = 0
        for number in numbers:
            if number.start not in values:
                continue
            after = self._text[number.end : number.end + 1]
            product = "*" if after.isalpha() or after == "(" else ""
            pieces.append(f"{self._text[end : number.start]}({values[number.start]!r}){product}")
            end = number.end
        return "".join(pieces) + self._text[end:]

    @staticmethod
    def _all_whole(numbers: Sequence[_Number]) -> bool:
        return all(number.value == int(number.value) and not number.mantissa for number in numbers)

    def _numbers(self, zeros: bool) -> List[_Number]:
        """The numbers that may be rounded. zeros: whole numbers may be rounded more coarsely."""
        found: List[_Number] = []
        degrees = [match.span() for match in _DEGREES.finditer(self._text)]
        for match in _NUMBER_OR_NAME.finditer(self._text):
            if not match.group(1) or any(low <= match.start() < high for low, high in degrees):
                continue
            after = self._text[match.end() :]
            mantissa = _TIMES_POWER_OF_TEN.match(after) is not None
            half = self._half_unit(match, mantissa, False)
            coarse = self._half_unit(match, mantissa, True) if zeros else half
            if coarse:
                matched = coarse > half and not self._rounded and match.group(0) not in self._alone
                value = float(match.group(0))
                found.append(_Number(match.start(), match.end(), value, coarse, mantissa, matched))
        return found

    def _half_unit(self, match: "re.Match[str]", mantissa: bool, zeros: bool) -> float:
        """Half a unit in the last place of a number: 0.005 for 1.41, 0.05e-19 for 3.3e-19, 0.5
        for 687 and for the 3 of 3*10^8, and with zeros 50 for 99800. 0 for a whole number of
        one or two digits, unless after ≈ or, with zeros, for one of two."""
        whole, _, digits = match.group(1).partition(".")
        exponent = match.group(2)
        if "." in match.group(1) or exponent or mantissa:
            return float(0.5 * 10.0 ** (-len(digits)) * float("1" + exponent if exponent else "1"))
        beside = self._text[: match.start()].rstrip("(- ")[-1:] + self._text[match.end() :].lstrip()[:1]
        if "^" in beside:
            return 0.0  # an exponent, or a base
        kept = whole.rstrip("0")
        if zeros and (len(kept) > 1 and len(whole) > 2 or kept and self._rounded and match.group(0) in self._alone):
            return float(0.5 * 10.0 ** (len(whole) - len(kept)))
        return 0.5 if len(whole) > 2 or self._rounded or (zeros and len(whole) == 2) else 0.0
