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
from utils.cas.symbolic_checks import SymbolicChecks
from utils.cas.step_relations import Relation, Statement, isolated, relations_of, with_parts

# Samples compared for each choice of signs, the draws they are picked from, and how many may
# be compared in vain
_SAMPLES = 3
_DRAWS = 40
_MISSES = 4
# Times after which no further sample is started, for positive letters and for all, and the
# time for comparing one, seconds
_POSITIVE_TIME_S = 3.0
_TIME_LIMIT_S = 6.0
_SAMPLE_TIME_S = 5.0
_OUT_OF_TIME = "the time for this check ran out"
# Solved sides that differ by more tell a wrong step from a rounded one
_TELLING = 0.01
# A solution is of use between these sizes, and when each letter still shows in it: a change of
# the letter by _NUDGE changes it by more than _FELT (relative). p = 1/(1 + e^(-17)) is 1 but
# for rounding, and ln(p/(1 - p)) cannot be read there.
_LEAST, _GREATEST = 1e-6, 1e6
_NUDGE = 1.01
_FELT = 1e-6
# Sizes of the sample values; the first ones make a readable example
_SIZES = (2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 1.5, 0.4, 2.3, 0.7, 4.1, 1.2, 6.3, 0.25, 8.6, 3.4, 1.7)

LettersFunction = Callable[[Dict[str, float]], Optional[float]]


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
        check: check_steps with other facts, for values that leave one letter, in some seconds.
        zero_counts: whether a solution 0 lost by a step is a loss for positive letters too, as
            it is for an unknown x but not for a radius or a time.
    """

    def __init__(
        self,
        steps: Sequence[RelationStep],
        target: str,
        given: Given,
        used: Sequence[float],
        check: Callable[[Given, float], Dict[str, Any]],
        zero_counts: bool,
    ) -> None:
        self._steps = steps
        self._target = target
        self._given = given
        self._check = check
        self._sizes = [size for size in _SIZES if size not in used]
        self._start = time.time()
        self._above_zero = Relation((target, "0"), (">=" if zero_counts else ">",))
        self._solved = [
            [SymbolicChecks.function_of_letters(side) for name, side in solved_sides(step) if name == target]
            for step in steps
        ]
        self._ranges: Dict[str, Tuple[float, float]] = {}
        self._equations: Optional[List[List[List[LettersFunction]]]] = None
        self.conditions = [with_parts(condition, given.put_into) for condition in given.conditions]
        names = {name for step in steps for name in step.variables}
        names |= {name for condition in self.conditions for name in names_of(condition)}
        self.others: List[str] = sorted(names - {target})

    def out_of_time(self) -> bool:
        return time.time() > self._start + _TIME_LIMIT_S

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
            allowed = StepSet(statement, name, Reach(), Clock(_SAMPLE_TIME_S))
        except Unreadable as error:
            raise Refused(f"the conditions in given cannot be used: {error}.") from None
        cells = cells_of(allowed.breakpoints, (), None)
        return list(pieces_of([cell for cell in cells if allowed.holds(cell)]))

    # ----- the samples --------------------------------------------------------------------

    def positive(self, any_target: bool) -> List[Sample]:
        """Samples with positive letters, the unknown too when it can be; [] when none were found.
        any_target: the unknown may have any sign: |x - a| < b to x < a + b is wrong below 0."""
        if any_target:
            return self._drawn([]) or self._worked_out([])
        above_zero = [self._above_zero]
        return self._drawn(above_zero) or self._worked_out(above_zero) or self._drawn([]) or self._worked_out([])

    def mixed(self, positive: FrozenSet[str] = frozenset(), count: int = _SAMPLES) -> List[Sample]:
        """Up to count samples with some negative letters, but none of positive."""
        found: List[Sample] = []
        extra = [Relation((self._target, "0"), (">",))] if self._target in positive else []
        misses = 0
        for values in self._ordered_draws(True, positive, False):
            if len(found) == count or misses > _MISSES or self.out_of_time():
                break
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
        for values in self._ordered_draws(False, frozenset(), bool(extra)):
            late = found and time.time() > self._start + _POSITIVE_TIME_S
            if len(found) == _SAMPLES or misses > _MISSES or late or self.out_of_time():
                break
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
            count = len(self._sizes)
            stride = next(step for step in range(3 + index % 4, 3 * count) if math.gcd(step, count) == 1)
            size = self._sizes[(index + number * stride + number // count) % count]
            if number % 5 >= 3 and index == number // 5 % len(self.others):
                size = float(format(size * (10 if number % 5 == 4 else 0.1), ".4g"))  # |x - 12|, |2x - 1|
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
            result = self._check(
                Given(self._given.values + texts, self._given.conditions + list(extra)), _SAMPLE_TIME_S
            )
        except ValueError:
            return None
        if _OUT_OF_TIME in result["summary"]:
            return None
        solutions = str(result["solutions"] or "no real solution")
        return None if solutions.startswith("no real solution") else result

    def _ordered_draws(self, signs: bool, positive: FrozenSet[str], above_zero: bool) -> List[Dict[str, float]]:
        """The draws for which some solved step has a real value (above 0, for above_zero), those
        first for which two solved steps differ: x = 2 tells |x - 3| from x - 3. Draws with an
        extreme solution come last."""
        telling: List[Dict[str, float]] = []
        others: List[Dict[str, float]] = []
        extreme: List[Dict[str, float]] = []
        for number in range(_DRAWS):
            values = self.draw(number, signs, positive)
            if values is None:
                continue
            solved = [[side(values) for side in sides] for sides in self._solved if sides]
            real = [[value for value in row if value is not None] for row in solved]
            if solved and not any(value >= 0 or not above_zero for row in real for value in row):
                continue
            whole = [sorted(row) for row, sides in zip(real, solved) if len(row) == len(sides)]
            if any(_differ(before, after) for before, after in zip(whole, whole[1:])):
                telling.append(values)
            elif self._extreme(values):
                extreme.append(values)
            else:
                others.append(values)
        return telling + others + extreme

    def _extreme(self, values: Dict[str, float]) -> bool:
        """Whether the solution is very large or small for these values, or some letter of its
        formula hardly shows in it."""
        for side in [side for sides in self._solved for side in sides]:
            solution = side(values)
            if solution is None or solution == 0:
                continue
            if not _LEAST < abs(solution) < _GREATEST:
                return True
            for name in self.others:
                nudged = side({**values, name: values[name] * _NUDGE})
                if nudged is not None and abs(nudged - solution) <= _FELT * abs(solution) and self._matters(side, name):
                    return True
        return False

    def _matters(self, side: LettersFunction, name: str) -> bool:
        """Whether side depends on name: at letters near 1, where nothing is extreme."""
        near = {other: 1.0 + 0.1 * index for index, other in enumerate(self.others)}
        first, second = side(near), side({**near, name: near[name] * _NUDGE})
        return first is not None and second is not None and abs(first - second) > _FELT * abs(first)

    def hold_for_every_target(self, values: Dict[str, float]) -> bool:
        """Whether a step before the last is true for any value of the unknown: a*x = a*y with a = 0."""
        if self._equations is None:
            self._equations = [
                [
                    [SymbolicChecks.function_of_letters(part) for part in relation.parts]
                    for relation in relations_of(step.statement)
                ]
                for step in self._steps[:-1]
            ]
        for relations in self._equations:
            rows = [
                [part({**values, self._target: point}) for part in parts]
                for parts in relations
                for point in (1.37, -2.91, 4.73)
            ]
            if all(None not in row and not _differ(row[:-1], row[1:], 1e-9) for row in rows):
                return True
        return False


def _differ(before: Sequence[Any], after: Sequence[Any], tolerance: float = _TELLING) -> bool:
    if len(before) != len(after):
        return True
    return any(abs(one - two) > tolerance * max(abs(one), abs(two), 1e-9) for one, two in zip(before, after))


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
