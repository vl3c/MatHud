"""Whether a step differs from the one before only because its decimals are rounded (check_steps).

1/r = 10/21 to 1/r = 0.476 changes the solution, but 0.476 stands for any number from 0.4755
to 0.4765. A decimal that is new in a step may be off by half a unit in its last place, so a
solution of the step before explains the step when moving its new decimals that far makes
lhs = rhs there. A whole number is rounded only after ≈ or when it has three digits or more
(687 for 686.7). Zeros at its end may be rounded places too (99800 for 99768): that is taken
as rounding after ≈ or in 3*10^8, and is otherwise only likely.
"""

from __future__ import annotations

import re
from typing import List, NamedTuple, Optional, Sequence, Set, Tuple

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
# Two numbers with the operation between them, read with the text after them
_OPERATION = re.compile(r"(?=(?<![\w.])(\d+\.?\d*|\.\d+)\s*([*/^])\s*(\d+\.?\d*|\.\d+)(?![\w.]))")
_WHOLE_POWER = re.compile(r"\^\s*\(?\s*\d+(?![\d.])\s*(?:\)|(?!/))")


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
    exact: Sequence[Piece], written: Sequence[Piece], previous: Statement, step: Statement, variable: str
) -> Optional[Rounding]:
    """How rounding turns the set exact into the set written of step, or None when it does not:
    the intervals pair up, and each pair of ends is one point or explained by step's new
    decimals (those previous does not have)."""
    if not exact or len(exact) != len(written):
        return None
    kind = ROUNDED
    ends: List[Tuple[float, float]] = []
    for one, other in zip(exact, written):
        if (one.lower_closed, one.upper_closed) != (other.lower_closed, other.upper_closed):
            return None
        for true_end, written_end in ((one.lower, other.lower), (one.upper, other.upper)):
            if true_end == written_end or same_breakpoint(true_end, written_end):
                continue
            if abs(true_end) == float("inf") or abs(written_end) == float("inf"):
                return None
            found = _explained(true_end, written_end, step, previous, variable)
            if found is None or (found == CUT_OFF and abs(written_end) > abs(true_end)):
                return None
            kind = found if found != ROUNDED else kind
            ends.append((true_end, written_end))
    return Rounding(kind, ends) if ends else None


def _numbers(text: str) -> List[str]:
    return [match.group(0) for match in _NUMBER_OR_NAME.finditer(text) if match.group(1)]


def _explained(point: float, written: float, step: Statement, previous: Statement, variable: str) -> Optional[str]:
    """How rounding explains point at a relation of step that holds at written: ROUNDED when its
    new decimals moved by half a unit in their last place make it hold at point, CUT_OFF when
    moved by up to one unit (or a 5 was rounded down), LIKELY when nothing but ≈ would tell:
    zeros at the end of a whole number have to be rounded places (6200 for 6170), a decimal is
    written as a whole number of two digits (x = 36), or several numbers are new though
    nothing had to be rounded."""
    old = {number for relation in relations_of(previous) for part in relation.parts for number in _numbers(part)}
    found: List[str] = []
    for relation in relations_of(step):
        for index in range(len(relation.signs)):
            pair = _Pair(relation, index, old, variable)
            if not pair.holds(written, point):
                continue
            distance = pair.distance(point, relation.rounded)
            if pair.moved > 1 and pair.whole and not relation.rounded:
                continue  # 12^2 + 13^2 as 144 + 170 is a slip
            if distance is not None and distance < 2.0 - 1e-6:
                if distance > 1.0 + 1e-6:
                    found.append(CUT_OFF)
                elif relation.rounded or pair.moved == 1 or _needs_rounding(previous, step, pair.longest):
                    return ROUNDED
                else:
                    found.append(LIKELY)
            elif not relation.rounded:
                distance = pair.distance(point, True)
                if distance is not None and distance <= 1.0 + 1e-6 and pair.moved == 1:
                    found.append(LIKELY)
    return found[0] if found else None


def _needs_rounding(previous: Statement, step: Statement, digits: int) -> bool:
    """Whether the numbers of a step can only be written rounded in the next one: it has a
    function, pi or e, a number or a product, quotient or power of numbers with more
    significant digits than that (1/220, not 12^2), or a division the step works out."""
    from utils.cas.equivalence import value_text

    kept = sum(_DEGREES.sub("", part).count("/") for relation in relations_of(step) for part in relation.parts)
    divisions = 0
    for relation in relations_of(previous):
        for part in relation.parts:
            text = _DEGREES.sub("", part)
            names = [match.group(0) for match in _NUMBER_OR_NAME.finditer(text) if not match.group(1)]
            if any(len(name) > 1 or name == "e" for name in names):
                return True
            if any(_significant(number) > digits for number in _numbers(text)):
                return True
            if text.count("^") > len(_WHOLE_POWER.findall(text)):
                return True
            divisions += text.count("/")
            for match in _OPERATION.finditer(text):
                first, operation, second = float(match.group(1)), match.group(2), float(match.group(3))
                divisions -= operation == "/"
                if operation == "*":
                    value = first * second
                elif operation == "/":
                    value = first / second if second else 0.0
                else:
                    value = first**second if abs(second) <= 20 else 0.0
                if _significant(value_text(value)) > digits:
                    return True
    return divisions > kept


def _significant(number: str) -> int:
    return len(re.split("[eE]", number)[0].replace(".", "").lstrip("0"))


class _Pair:
    """Two neighbouring sides of a relation, as lhs - rhs, whose new numbers may be rounded.

    Attributes:
        moved: how many numbers the last distance() moved; whole: they are all whole numbers.
        longest: the most significant digits among them.
    """

    def __init__(self, relation: Relation, index: int, old: Set[str], variable: str) -> None:
        self._sides = relation.parts[index : index + 2]
        # the one number of x = 36 or x = 36°
        self._alone = ""
        if variable in [side.strip("() ") for side in self._sides]:
            self._alone = "".join(
                _DEGREES.sub("", side).strip("() ") for side in self._sides if side.strip("() ") != variable
            )
        self._text = f"({self._sides[0]})-({self._sides[1]})"
        self._old = old
        self._variable = variable
        self._rounded = relation.rounded
        self.moved = 0
        self.whole = True
        self.longest = 0

    def _difference(self, text: str, at: float) -> Optional[float]:
        from utils.cas.symbolic_checks import SymbolicChecks

        function = SymbolicChecks.real_function(text, self._variable)
        return function(at) if function is not None else None

    def holds(self, written: float, point: float) -> bool:
        """Whether written, and not point, is a root of lhs - rhs."""
        centre, at_written = self._difference(self._text, point), self._difference(self._text, written)
        return centre is not None and at_written is not None and abs(at_written) <= 1e-3 * abs(centre)

    def distance(self, point: float, zeros: bool) -> Optional[float]:
        """|lhs - rhs| at point in units of what moving the new numbers by half a unit changes
        it. A 5 rounded down (147 for 147.5) counts a little over 1, and with several numbers a
        distance of just 1, a slip of one unit in one of them, is none. zeros: a whole number
        may be rounded more coarsely."""
        centre = self._difference(self._text, point) or 0.0
        total = 0.0
        self.moved, self.whole, self.longest = 0, True, 0
        rounded_down = False
        degrees = [found.span() for found in _DEGREES.finditer(self._text)]
        for match in _NUMBER_OR_NAME.finditer(self._text):
            if any(low <= match.start() < high for low, high in degrees):
                continue
            after = self._text[match.end() :]
            half = 0.0
            if match.group(1) and (match.group(0) not in self._old or match.group(0) == self._alone):
                half = self._half_unit(match, after, zeros)
            if not half:
                continue
            value = float(match.group(0))
            product = "*" if after[:1].isalpha() or after[:1] == "(" else ""
            changed = [
                self._difference(f"{self._text[: match.start()]}({value + side * half!r}){product}{after}", point)
                for side in (-1, 1)
            ]
            total += max([abs(one - centre) for one in changed if one is not None] or [0.0])
            rounded_down = changed[1] is not None and abs(changed[1]) <= 1e-6 * abs(centre)
            self.longest = max(self.longest, _significant(match.group(0)))
            self.moved += 1
            self.whole = self.whole and match.group(0).isdigit()
        if total <= 0:
            return None
        distance = abs(centre) / total
        if self.moved > 1 and abs(distance - 1.0) <= 1e-6:
            return None
        return distance + (1e-5 if rounded_down else 0.0)

    def _half_unit(self, match: "re.Match[str]", following: str, zeros: bool) -> float:
        """Half a unit in the last place of a number: 0.005 for 1.41, 0.05e-19 for 3.3e-19, 0.5
        for 687 and for the 3 of 3*10^8, and with zeros 50 for 99800. 0 for a whole number of
        one or two digits, unless after ≈ or, with zeros, for the 36 of x = 36."""
        whole, _, digits = match.group(1).partition(".")
        exponent = match.group(2)
        scale = float("1" + exponent if exponent else "1")
        if "." in match.group(1) or exponent or _TIMES_POWER_OF_TEN.match(following):
            return float(0.5 * 10.0 ** (-len(digits)) * scale)
        if len(whole) < 3:
            if self._rounded and zeros and match.group(0) == self._alone and whole.endswith("0") and whole != "0":
                return 5.0
            return 0.5 if self._rounded or (zeros and len(whole) == 2 and match.group(0) == self._alone) else 0.0
        kept = whole.rstrip("0")
        alone = match.group(0) in [_DEGREES.sub("", side).strip("() ") for side in self._sides]
        if not (zeros and alone) or not kept or (len(kept) == 1 and not self._rounded):
            return 0.5
        return float(0.5 * 10.0 ** (len(whole) - len(kept)))
