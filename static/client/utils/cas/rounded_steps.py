"""Whether a step differs from the one before only because its decimals are rounded (check_steps).

1/r = 10/21 to 1/r = 0.476 changes the solution, but 0.476 stands for any number from 0.4755
to 0.4765. A decimal that is new in a step may be off by half a unit in its last place, so a
solution of the step before explains the step when moving its new decimals that far makes
lhs = rhs there. A whole number is rounded only after ≈ or when it has three digits or more
(687 for 686.7).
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


class Rounding(NamedTuple):
    """kind: ROUNDED, or CUT_OFF for 0.66 written for 2/3. ends: (exact, written) pairs."""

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
    old = {number for relation in relations_of(previous) for part in relation.parts for number in _numbers(part)}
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
            found = _explained(true_end, written_end, step, old, variable)
            if found is None or (found == CUT_OFF and abs(written_end) > abs(true_end)):
                return None
            kind = CUT_OFF if found == CUT_OFF else kind
            ends.append((true_end, written_end))
    return Rounding(kind, ends) if ends else None


def _numbers(text: str) -> List[str]:
    return [match.group(0) for match in _NUMBER_OR_NAME.finditer(text) if match.group(1)]


def _explained(point: float, written: float, step: Statement, old: Set[str], variable: str) -> Optional[str]:
    """ROUNDED or CUT_OFF when a relation of step that holds at written holds at point with its new
    decimals moved by half a unit, or by one unit, in their last place."""
    best: Optional[str] = None
    for relation in relations_of(step):
        for index in range(len(relation.signs)):
            distance = _distance(relation, index, point, written, old, variable)
            if distance is not None and distance <= 1.0 + 1e-6:
                return ROUNDED
            if distance is not None and distance < 2.0 - 1e-6:
                best = CUT_OFF
    return best


def _distance(
    relation: Relation, index: int, point: float, written: float, old: Set[str], variable: str
) -> Optional[float]:
    """|lhs - rhs| at point in units of what moving the new decimals by half a unit changes it;
    None when written is no root of lhs - rhs."""
    from utils.cas.symbolic_checks import SymbolicChecks

    text = f"({relation.parts[index]})-({relation.parts[index + 1]})"

    def difference(changed: str, at: float = point) -> Optional[float]:
        function = SymbolicChecks.real_function(changed, variable)
        return function(at) if function is not None else None

    centre, at_written = difference(text), difference(text, written)
    if centre is None or at_written is None or abs(at_written) > 1e-3 * abs(centre):
        return None
    total = 0.0
    for match in _NUMBER_OR_NAME.finditer(text):
        half = _half_unit(match, relation.rounded) if match.group(1) and match.group(0) not in old else 0.0
        if not half:
            continue
        value = float(match.group(0))
        moved = [
            difference(f"{text[: match.start()]}({value + side * half!r}){text[match.end() :]}") for side in (-1, 1)
        ]
        total += max([abs(one - centre) for one in moved if one is not None] or [0.0])
    return abs(centre) / total if total > 0 else None


def _half_unit(match: "re.Match[str]", whole_numbers: bool) -> float:
    """Half a unit in the last place of a number: 0.005 for 1.41, 0.05e-19 for 3.3e-19; 0 for a
    whole number of one or two digits unless whole_numbers."""
    whole, _, digits = match.group(1).partition(".")
    exponent = match.group(2)
    if "." not in match.group(1) and not exponent and not whole_numbers and len(whole) < 3:
        return 0.0
    return float(0.5 * 10.0 ** (-len(digits)) * float("1" + exponent if exponent else "1"))
