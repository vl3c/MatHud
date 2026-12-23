"""Sample values for the letters of a formula, and what check_steps says with them.

FormulaSamples draws values for every letter but the one solved for. Positive values come
first: most letters are lengths, masses and times. A draw counts only when step 1 then has a
solution. When no draw does, because the solved step is real exactly where step 1 is not
(b = sqrt(a^2 - c^2) from c^2 = a^2 + b^2), a solution is chosen first and another letter is
worked out from step 1.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, FrozenSet, List, NamedTuple, Optional, Sequence, Tuple

from utils.cas.equivalence import NOT_EQUIVALENT, value_text
from utils.cas.misread_names import variables_in
from utils.cas.relation_input import Given, Refused, RelationStep, names_of
from utils.cas.relation_readings import Clock, Unreadable
from utils.cas.solution_sets import Reach, StepSet, cells_of, pieces_of
from utils.cas.step_relations import Relation, Statement, isolated, relations_of, with_parts

# Samples compared for each choice of signs, the draws tried to find them, and how many may
# be compared in vain
_SAMPLES = 3
_DRAWS = 60
_MISSES = 4
# Time after which no further sample is started, seconds
_TIME_LIMIT_S = 6.0
# Sizes of the sample values; the first ones make a readable example
_SIZES = (2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 1.5, 0.4, 2.3, 0.7, 4.1, 1.2, 6.3, 0.25, 8.6, 3.4, 1.7)


class Sample(NamedTuple):
    """Values for the letters beside the unknown, and the result of check_steps with them."""

    values: Dict[str, float]
    result: Dict[str, Any]


class FormulaSamples:
    """The samples for one derivation.

    Args:
        steps: the steps, prepared.
        target: the letter the steps are compared for.
        given: the facts passed in given.
        used: the numbers written in the steps, which are no sample values: y = 2 hides a slip
            in (x - 1)*(y - 2) = 0.
        check: check_steps with other facts, for values that leave one letter.
    """

    def __init__(
        self,
        steps: Sequence[RelationStep],
        target: str,
        given: Given,
        used: Sequence[float],
        check: Callable[[Given], Dict[str, Any]],
    ) -> None:
        self._steps = steps
        self._target = target
        self._given = given
        self._check = check
        self._sizes = [size for size in _SIZES if size not in used]
        self._end = time.time() + _TIME_LIMIT_S
        self._ranges: Dict[str, Tuple[float, float]] = {}
        self.conditions = [with_parts(condition, given.put_into) for condition in given.conditions]
        names = {name for step in steps for name in step.variables}
        names |= {name for condition in self.conditions for name in names_of(condition)}
        self.others: List[str] = sorted(names - {target})

    def out_of_time(self) -> bool:
        return time.time() > self._end

    def range_of(self, name: str) -> Tuple[float, float]:
        """The least and greatest value the conditions on name alone allow."""
        if name not in self._ranges:
            low, high = -math.inf, math.inf
            for condition in [one for one in self.conditions if names_of(one) == [name]]:
                pieces = self._pieces(condition, name)
                if not pieces:
                    raise Refused(f"no {name} satisfies the conditions in given.")
                low, high = max(low, pieces[0].lower), min(high, pieces[-1].upper)
            if low > high:
                raise Refused(f"no {name} satisfies the conditions in given.")
            self._ranges[name] = (low, high)
        return self._ranges[name]

    @staticmethod
    def _pieces(statement: Statement, name: str) -> List[Any]:
        """The intervals and points of name for which statement holds."""
        try:
            allowed = StepSet(statement, name, Reach(), Clock(_TIME_LIMIT_S))
        except Unreadable as error:
            raise Refused(f"the conditions in given cannot be used: {error}.") from None
        cells = cells_of(allowed.breakpoints, (), None)
        return list(pieces_of([cell for cell in cells if allowed.holds(cell)]))

    # ----- the samples --------------------------------------------------------------------

    def positive(self) -> List[Sample]:
        """Samples with positive letters, the unknown too when it can be; [] when none were found."""
        above_zero = [Relation((self._target, "0"), (">=",))]
        return self._drawn(above_zero) or self._worked_out(above_zero) or self._drawn([]) or self._worked_out([])

    def mixed(self, positive: FrozenSet[str] = frozenset()) -> List[Sample]:
        """Samples with some negative letters, but none of positive."""
        found: List[Sample] = []
        extra = [Relation((self._target, "0"), (">",))] if self._target in positive else []
        misses = 0
        for number in range(_DRAWS):
            if len(found) == _SAMPLES or misses > _MISSES or self.out_of_time():
                break
            values = self.draw(number, True, positive)
            if values is None or not self._solved_value_exists(values, False):
                continue
            result = self.compared(values, extra)
            if result is None:
                misses += 1
            else:
                found.append(Sample(values, result))
        return found

    def _drawn(self, extra: Sequence[Statement]) -> List[Sample]:
        """Draws for which the solved step has a value. extra: conditions beside the given ones."""
        found: List[Sample] = []
        misses = 0
        for number in range(_DRAWS):
            if len(found) == _SAMPLES or misses > _MISSES or self.out_of_time():
                break
            values = self.draw(number, False)
            if values is None or not self._solved_value_exists(values, bool(extra)):
                continue
            result = self.compared(values, extra)
            if result is None and extra:
                # The solved step has a solution above 0 and step 1 has none: a sign slip shows below 0
                result = self.compared(values, [])
                if result is not None and result["verdict"] != NOT_EQUIVALENT:
                    result = None
            if result is None:
                misses += 1
            else:
                found.append(Sample(values, result))
        return found

    def _worked_out(self, extra: Sequence[Statement]) -> List[Sample]:
        """Samples for a chosen solution of step 1, with one other letter worked out from it."""
        first = self._steps[0]
        solved = [name for name, _ in solved_sides(first)]
        names = sorted(set(first.variables) - {self._target}, key=lambda name: name not in solved)
        found: List[Sample] = []
        for number in range(_SAMPLES):
            for name in names if self._target in first.variables else []:
                if self.out_of_time():
                    return found
                values = self.draw(number, False)
                value = self._worked_out_value(name, values, number) if values is not None else None
                if values is None or value is None or (extra and value <= 0):
                    continue
                values[name] = value
                result = self.compared(values, extra)
                if result is not None:
                    found.append(Sample(values, result))
                    break
        return found

    def _worked_out_value(self, name: str, values: Dict[str, float], number: int) -> Optional[float]:
        """The value of name for which step 1 has a solution of the size of a sample value."""
        low, high = self.range_of(self._target)
        size = self._sizes[(2 * number + 1) % len(self._sizes)]
        solution = size if low < size < high else self._inside(low, high, size)
        others = {**values, self._target: solution}
        del others[name]
        put_in = Given([(one, value_text(value)) for one, value in others.items()], []).put_into
        try:
            pieces = self._pieces(with_parts(self._steps[0].statement, put_in), name)
        except Refused:
            return None
        lowest, highest = self.range_of(name)
        points = [self._short(self._inside(one.lower, one.upper, 1.0), one.lower, one.upper) for one in pieces]
        allowed = [point for point in points if lowest <= point <= highest]
        return max(allowed) if allowed else None

    @staticmethod
    def _short(value: float, low: float, high: float) -> float:
        """value to four digits when it stays between low and high; a point is only shortened."""
        short = float(format(value, ".4g"))
        return short if low == high or low < short < high else value

    @staticmethod
    def _inside(low: float, high: float, size: float) -> float:
        """A number between low and high that lies about size from an end."""
        if low == high:
            return low
        if math.isfinite(low) and math.isfinite(high):
            return low + (high - low) * (size % 1.9 + 0.05) / 2
        if math.isfinite(low):
            return low + size
        return high - size if math.isfinite(high) else size

    def draw(self, number: int, signs: bool, positive: FrozenSet[str] = frozenset()) -> Optional[Dict[str, float]]:
        """The values of one draw, None when it is of no use. signs: some negative, but none of positive."""
        values: Dict[str, float] = {}
        for index, name in enumerate(self.others):
            size = self._sizes[(index + number * (3 + index % 4) + number // 5) % len(self._sizes)]
            low, high = self.range_of(name)
            if name in positive:
                low = max(low, 0.0)
            if low == -math.inf and high == math.inf:
                value = -size if signs and (number >> (index % 5)) % 2 == 1 else size
            else:
                value = self._inside(low, high, size)
            values[name] = self._short(value, low, high)
        if len(set(values.values())) < len(values):
            return None  # N = N0 hides a slip in ln(N/N0)
        if signs and all(value > 0 for value in values.values()) and number % 3:
            return None
        return values

    def compared(self, values: Dict[str, float], extra: Sequence[Statement]) -> Optional[Dict[str, Any]]:
        """The result with these values; None when they break a condition or step 1 has no solution."""
        texts = [(name, value_text(value)) for name, value in values.items()]
        try:
            result = self._check(Given(self._given.values + texts, self._given.conditions + list(extra)))
        except ValueError:
            return None
        solutions = str(result["solutions"] or "no real solution")
        return None if solutions.startswith("no real solution") else result

    def _solved_value_exists(self, values: Dict[str, float], positive: bool) -> bool:
        """A quick look at the last step solved for the unknown, before the steps are compared:
        whether its other side is a real number, and not negative."""
        from utils.cas.symbolic_checks import SymbolicChecks

        put_in = Given([(name, value_text(value)) for name, value in values.items()], []).put_into
        for step in reversed(self._steps):
            solved = [side for name, side in solved_sides(step) if name == self._target]
            if solved:
                numbers = [SymbolicChecks.numeric_value(put_in(side)) for side in solved]
                return any(number is not None and (number >= 0 or not positive) for number in numbers)
        return True


def solved_sides(step: RelationStep) -> List[Tuple[str, str]]:
    """(name, what it is compared with) for each letter alone on a side or in the middle of a chain."""
    found: List[Tuple[str, str]] = []
    for relation in relations_of(step.statement):
        for index, sign in enumerate(relation.signs):
            alone = isolated(Relation(relation.parts[index : index + 2], (sign,)), variables_in)
            if alone is not None:
                found.append((alone[0], alone[2]))
    names = [name for name, _ in found]
    middle = [name for name in names if names.count(name) > 1]
    return [side for side in found if side[0] == middle[0]] if middle else found
