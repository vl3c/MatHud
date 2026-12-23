"""Checking the steps of a rearranged formula, which has several letters (check_steps).

v = u + a*t to t = (v - u)/a is checked for one letter, the one the last step solves for (t).
The other letters get sample values, and relation_checker compares the steps as equations in t.

With every letter positive a right step has the same solutions for all samples, so a
difference there is a mistake. The letters of most formulas are lengths, masses and times,
and r = sqrt(A/pi) is right for them though A = pi*r^2 also holds for -r: steps that agree
for positive letters and differ for others are undecided, with the condition to pass.
"""

from __future__ import annotations

import math
import re
import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

from utils.cas.equivalence import EQUIVALENT, NOT_EQUIVALENT, UNDECIDED, value_text
from utils.cas.misread_names import glued_names, misread_pair, variables_in
from utils.cas.relation_input import Given, Refused, RelationStep, names_of
from utils.cas.relation_readings import Clock, Unreadable
from utils.cas.solution_sets import Reach, StepSet, cells_of, pieces_of
from utils.cas.step_records import GAINS, LOSES, full_result, undecided
from utils.cas.step_relations import Relation, Statement, isolated, relations_of, with_parts

# Samples compared for each choice of signs, and the draws tried to find them
_SAMPLES = 3
_DRAWS = 60
# Time after which no further sample is started, seconds
_TIME_LIMIT_S = 6.0
# Sizes of the sample values; the first ones make a readable example
_SIZES = (2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 1.5, 0.4, 2.3, 0.7, 4.1, 1.2, 6.3, 0.25, 8.6, 3.4, 1.7)
# Letters that are unknowns when several of them appear, not constants of a formula
_UNKNOWNS = {"x", "y", "z"}
_NUMBER = re.compile(r"(?<![\w.])(?:\d+\.?\d*|\.\d+)")
_DIVISOR = re.compile(r"/\s*(\((?:[^()]|\([^()]*\))*\)|[A-Za-z_]\w*)")


class Sample(NamedTuple):
    """Values for the letters beside the unknown, and the result of check_steps with them."""

    values: Dict[str, float]
    result: Dict[str, Any]


class FormulaChecker:
    """The verdicts on steps with several letters.

    Args:
        steps: the steps, prepared.
        given: the facts passed in given.
        check: check_steps with other facts, for values that leave one letter.
    """

    def __init__(self, steps: Sequence[RelationStep], given: Given, check: Callable[[Given], Dict[str, Any]]) -> None:
        self._steps = list(steps)
        self._given = given
        self._check = check
        self._conditions = [with_parts(condition, given.put_into) for condition in given.conditions]
        self._end = time.time() + _TIME_LIMIT_S
        self._ranges: Dict[str, Tuple[float, float]] = {}
        self.target = self._solved_letter()
        names = {name for step in self._steps for name in step.variables}
        names |= {name for condition in self._conditions for name in names_of(condition)}
        self._others = sorted(names - {self.target})
        # A value that is also a number of the steps can hide a slip: y = 2 in (x - 1)*(y - 2) = 0
        used = {float(text) for step in self._steps for part in _parts(step) for text in _NUMBER.findall(part)}
        self._sizes = [size for size in _SIZES if size not in used]

    # ----- the letters --------------------------------------------------------------------

    def _solved_letter(self) -> str:
        """The letter the last step has alone on a side, or the last step that has one; else a
        letter of every step, x or y when it is one."""
        for step in reversed(self._steps):
            alone = [side[0] for side in _solved_sides(step)]
            if alone:
                return alone[0]
        shared: Set[str] = set(self._steps[0].variables)
        for step in self._steps:
            shared &= set(step.variables)
        names = sorted(shared or self._steps[0].variables)
        return next((name for name in ("x", "y") if name in names), names[0])

    def _range_of(self, name: str) -> Tuple[float, float]:
        """The least and greatest value the conditions on name alone allow."""
        if name not in self._ranges:
            alone = [condition for condition in self._conditions if names_of(condition) == [name]]
            low, high = -math.inf, math.inf
            for condition in alone:
                try:
                    allowed = StepSet(condition, name, Reach(), Clock(_TIME_LIMIT_S))
                except Unreadable as error:
                    raise Refused(f"the conditions in given cannot be used: {error}.") from None
                cells = cells_of(allowed.breakpoints, (), None)
                pieces = pieces_of([cell for cell in cells if allowed.holds(cell)])
                if not pieces:
                    raise Refused(f"no {name} satisfies the conditions in given.")
                low, high = max(low, pieces[0].lower), min(high, pieces[-1].upper)
            if low > high:
                raise Refused(f"no {name} satisfies the conditions in given.")
            self._ranges[name] = (low, high)
        return self._ranges[name]

    # ----- the samples --------------------------------------------------------------------

    def _draw(self, number: int, signs: bool) -> Optional[Dict[str, float]]:
        """The values of one draw, None when a condition rules them out. signs: some negative."""
        values: Dict[str, float] = {}
        for index, name in enumerate(self._others):
            size = self._sizes[(index + number * (3 + index % 4) + number // 5) % len(self._sizes)]
            low, high = self._range_of(name)
            if math.isfinite(low) and math.isfinite(high):
                value = low + (high - low) * (size % 1.9 + 0.05) / 2
            elif math.isfinite(low) and low != 0:
                value = low + size
            elif math.isfinite(high) and high != 0:
                value = high - size
            else:
                negative = high == 0 or (signs and low != 0 and (number >> (index % 5)) % 2 == 1)
                value = -size if negative else size
            short = float(format(value, ".4g"))
            values[name] = short if low < short < high else value
        if len(set(values.values())) < len(values):
            return None  # N = N0 hides a slip in ln(N/N0)
        if signs and all(value > 0 for value in values.values()) and number % 3:
            return None
        return values

    def _samples(self, extra: Sequence[Statement], signs: bool) -> List[Sample]:
        """Up to _SAMPLES draws for which step 1 has solutions, compared. extra: conditions that
        go with the given ones."""
        found: List[Sample] = []
        for number in range(_DRAWS):
            if len(found) == _SAMPLES or (found and time.time() > self._end):
                break
            values = self._draw(number, signs)
            if values is None or not self._has_solutions(values, bool(extra)):
                continue
            result = self._compared(values, extra)
            if result is None and extra and not signs:
                # The solved step has a solution above 0 and step 1 has none: a sign slip shows below 0
                result = self._compared(values, [])
                if result is None or result["verdict"] != NOT_EQUIVALENT:
                    continue
            if result is not None:
                found.append(Sample(values, result))
        return found

    def _compared(self, values: Dict[str, float], extra: Sequence[Statement]) -> Optional[Dict[str, Any]]:
        """The result with these values; None when they break a condition or step 1 has no solution."""
        texts = [(name, value_text(value)) for name, value in values.items()]
        try:
            result = self._check(Given(self._given.values + texts, self._given.conditions + list(extra)))
        except ValueError:
            return None
        solutions = str(result["solutions"] or "no real solution")
        return None if solutions.startswith("no real solution") else result

    def _has_solutions(self, values: Dict[str, float], positive: bool) -> bool:
        """A quick look at the solved step, before the steps are compared: whether its other side
        is a real number, and not negative."""
        from utils.cas.symbolic_checks import SymbolicChecks

        put_in = Given([(name, value_text(value)) for name, value in values.items()], []).put_into
        for step in reversed(self._steps):
            solved = [side for name, side in _solved_sides(step) if name == self.target]
            if solved:
                numbers = [SymbolicChecks.numeric_value(put_in(side)) for side in solved]
                return any(number is not None and (number >= 0 or not positive) for number in numbers)
        return True

    # ----- the verdicts -------------------------------------------------------------------

    def result(self) -> Dict[str, Any]:
        """What check_steps returns for these steps."""
        misread = self._misread()
        if misread is not None:
            return misread
        target = self.target
        positive = [Relation((target, "0"), (">=",))]
        samples = self._samples(positive, False) or self._samples([], False)
        if not samples:
            return self._all_undecided(
                f"no values of {_listed(self._others)} were found for which step 1 has a solution for {target}; "
                "pass values or conditions in given"
            )
        if all(sample.result["verdict"] == EQUIVALENT for sample in samples):
            return self._right(samples[0])
        shown = next((one for one in samples if one.result["verdict"] == NOT_EQUIVALENT), None)
        if shown is None:
            shown = next(one for one in samples if one.result["verdict"] != EQUIVALENT)
        elif self._has_inequalities():
            for other in self._samples([], True):
                if other.result["verdict"] == EQUIVALENT:
                    return self._all_undecided(_depends_on_signs(other, shown))
        records = [self._record(record, shown) for record in shown.result["steps"]]
        return self._whole(self._with_system(records), shown, [])

    def _right(self, sample: Sample) -> Dict[str, Any]:
        """The result when the steps agree for positive letters: what else they need."""
        zeros = self._dropped_factors()
        unknown = next((name for name in zeros if {name, self.target} <= _UNKNOWNS), None)
        if unknown is not None:  # x*y = 0 does not give x = 0
            shown = zeros[unknown]
            return self._whole([self._record(record, shown) for record in shown.result["steps"]], shown, [])
        records = self._with_signs([self._record(record, sample) for record in sample.result["steps"]])
        excluded = [f"{name} != {value_text(zeros[name].values[name])}" for name in sorted(zeros)]
        return self._whole(records, sample, excluded)

    def _has_inequalities(self) -> bool:
        signs = {sign for step in self._steps for relation in relations_of(step.statement) for sign in relation.signs}
        return bool(signs & {"<", "<=", ">", ">="})

    def _with_system(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """The records, undecided where a step may be the second equation of a system: x + y = 5,
        x - y = 1, 2x = 6 are no mistake, but each is no rewrite of the one before."""
        names = {name for step in self._steps for name in step.variables}
        left_out = [record["step"] for record in records if record["verdict"] == UNDECIDED]
        if len(names & _UNKNOWNS) < 2 or not left_out:
            return records
        reason = (
            "if this is another equation of a system, check_steps cannot compare them: solve the system with "
            "solve_system_of_equations, and check the steps for each unknown with the values of the others in given"
        )
        wrong = (NOT_EQUIVALENT, LOSES, GAINS)
        return [
            undecided(record["step"], reason)
            if record["verdict"] in wrong and record["step"] < max(left_out)
            else record
            for record in records
        ]

    def _misread(self) -> Optional[Dict[str, Any]]:
        """The result when a step is not read as it was written, or cannot be read."""
        records: List[Dict[str, Any]] = []
        for previous, step in zip(self._steps, self._steps[1:]):
            glued = glued_names(previous, step)
            unread = step if step.problem else previous
            reason = misread_pair(previous, step) or (glued[0].reason if glued else "")
            if not reason and unread.problem:
                reason = f"step {unread.number}: {unread.problem}"
            records.append(undecided(step.number, reason) if reason else {})
        if not any(records):
            return None
        left = "the other steps were not compared, because a step beside them cannot be read"
        filled = [record or undecided(index + 2, left) for index, record in enumerate(records)]
        return dict(full_result(filled, UNDECIDED, None, None, "", []))

    def _all_undecided(self, reason: str) -> Dict[str, Any]:
        records = [undecided(step.number, reason) for step in self._steps[1:]]
        return dict(full_result(records, UNDECIDED, None, None, "", []))

    def _record(self, record: Dict[str, Any], sample: Sample) -> Dict[str, Any]:
        """A step's record for one sample, as the record for the formula."""
        number = record["step"]
        if record["verdict"] in (NOT_EQUIVALENT, LOSES, GAINS):
            brought = self._numbers_put_in(number)
            if brought:
                return dict(undecided(number, brought))
        where = ", ".join(f"{name} = {value_text(sample.values[name])}" for name in self._names_near(number))
        shown = dict(record)
        if "reason" in shown and where:
            shown["reason"] = f"with {where}: {shown['reason']}"
        if str(shown.get("note", "")).startswith("the numbers are rounded"):
            shown["note"] = "the numbers are rounded"
        elif "drops" in str(shown.get("note", "")) and where:
            shown["note"] = f"with {where}, it {shown['note']}"
        return shown

    def _names_near(self, number: int) -> List[str]:
        names = set(self._steps[0].variables + self._steps[number - 2].variables + self._steps[number - 1].variables)
        return [name for name in self._others if name in names]

    def _numbers_put_in(self, number: int) -> str:
        """Why a step that differs is no mistake: it has a letter less and a number more (values
        typed for the letters), or a letter of its own."""
        previous, step = self._steps[number - 2], self._steps[number - 1]
        gone = sorted(set(previous.variables) - set(step.variables))
        new = sorted(set(step.variables) - {name for one in self._steps[: number - 1] for name in one.variables})
        if new:
            return (
                f"{_listed(new)} is not in the steps before; if it stands for something, pass that in given, "
                f"such as '{new[0]} = ...'"
            )
        before = {text for part in _parts(previous) for text in _NUMBER.findall(part)}
        numbers = [text for part in _parts(step) for text in _NUMBER.findall(part) if text not in before]
        if gone and numbers:
            values = ", ".join(f"'{name} = ...'" for name in gone[:3])
            return f"it has no {_listed(gone)} any more; pass what was put in for that in given, such as [{values}]"
        return ""

    def _with_signs(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """The records, undecided where a step differs for some negative values."""
        differing = self._differing(self._samples([], True))
        if not differing:
            return records
        first = self._others if self._has_inequalities() else [self.target]
        condition = ", ".join(f"'{name} > 0'" for name in [self.target] + self._others)
        for name in first[:3]:
            if not self._differing(self._samples([Relation((name, "0"), (">",))], True)):
                condition = f"'{name} > 0'"
                break
        reason = (
            "it follows when the letters are positive, but not for all numbers; if that is meant, pass "
            f"[{condition}] in given"
        )
        return [undecided(record["step"], reason) if record["step"] in differing else record for record in records]

    @staticmethod
    def _differing(samples: Sequence[Sample]) -> Set[int]:
        """The steps that are not equivalent in some sample that does not end right."""
        found: Set[int] = set()
        for sample in samples:
            if sample.result["verdict"] != EQUIVALENT:
                steps = [record["step"] for record in sample.result["steps"] if record["verdict"] != EQUIVALENT]
                found |= set(steps)
        return found

    def _whole(self, records: List[Dict[str, Any]], shown: Sample, excluded: Sequence[str]) -> Dict[str, Any]:
        verdicts = {record["step"]: record["verdict"] for record in records}
        first_wrong = shown.result["first_wrong_step"]
        if first_wrong is not None and verdicts[first_wrong] == UNDECIDED:
            wrong = [step for step, verdict in verdicts.items() if verdict in (NOT_EQUIVALENT, LOSES)]
            first_wrong = None if UNDECIDED in list(verdicts.values())[: wrong[0] - 2 if wrong else None] else wrong[0]
        verdict = NOT_EQUIVALENT if first_wrong else UNDECIDED if UNDECIDED in verdicts.values() else EQUIVALENT
        ending = ""
        if GAINS in verdicts.values() and verdict == EQUIVALENT:
            ending = "The last step has exactly the solutions of step 1."
        elif first_wrong and verdicts[first_wrong] == GAINS:
            ending = (
                "The last step still has a solution that does not solve step 1: check them and drop the extra ones."
            )
        return dict(full_result(records, verdict, first_wrong, None, ending, self._notes(excluded)))

    def _notes(self, excluded: Sequence[str]) -> List[str]:
        notes = [f"Checked for {self.target}, with sample values for {_listed(self._others)}."]
        assumed = [f"{divisor} != 0" for divisor in self._new_divisors()]
        assumed += [text for text in excluded if text not in assumed]
        if assumed:
            notes.append("Assumes " + " and ".join(assumed) + ".")
        return notes

    def _new_divisors(self) -> List[str]:
        """The factors the steps divide by that step 1 does not, when they have other letters only."""
        found: List[str] = []
        known = {factor for part in _parts(self._steps[0]) for factor in _divided_by(part)}
        for step in self._steps[1:]:
            for factor in [factor for part in _parts(step) for factor in _divided_by(part)]:
                names = variables_in(factor)
                if names and self.target not in names and factor not in known and factor not in found:
                    if not self._cannot_be_zero(factor, names):
                        found.append(factor)
        return found

    def _cannot_be_zero(self, factor: str, names: Sequence[str]) -> bool:
        """Whether given says so: r != 0, or every letter of a sum or product is above 0."""
        for condition in self._conditions:
            if isinstance(condition, Relation) and condition.signs == ("!=",):
                if {part.strip() for part in condition.parts} == {factor, "0"}:
                    return True
        ranges = [self._range_of(name) for name in names]
        return "-" not in factor and all(low >= 0 for low, _ in ranges)

    def _dropped_factors(self) -> Dict[str, Sample]:
        """The letters a step leaves out with a factor that may be 0 (a*x = a*y gives x = y unless
        a = 0), and for each a sample in which it is: 0 or a number of the step, for y - 5."""
        found: Dict[str, Sample] = {}
        values = self._draw(0, False)
        for previous, step in zip(self._steps, self._steps[1:]):
            for name in set(previous.variables) - set(step.variables) - {self.target}:
                low, high = self._range_of(name)
                numbers = [float(text) for part in _parts(previous) for text in _NUMBER.findall(part)][:3]
                for value in [0.0] + numbers + [-number for number in numbers]:
                    if values is None or name in found or not (low < value < high) or time.time() > self._end:
                        continue
                    zero = {**values, name: value}
                    result = self._compared(zero, [])
                    if result is not None and result["verdict"] == NOT_EQUIVALENT:
                        found[name] = Sample(zero, result)
        return found


def _parts(step: RelationStep) -> List[str]:
    return [part for relation in relations_of(step.written) for part in relation.parts]


def _divided_by(part: str) -> List[str]:
    """The factors part is divided by: 2*pi*r gives r, m*c^2 gives m and c, (a - b) gives a - b."""
    found: List[str] = []
    for text in _DIVISOR.findall(part):
        divisor = _bare(text)
        factors = [divisor] if "(" in divisor or re.search(r"[-+/]", divisor) else divisor.split("*")
        found += [factor.split("^")[0].strip() if len(factors) > 1 else factor.strip() for factor in factors]
    return found


def _depends_on_signs(right: Sample, wrong: Sample) -> str:
    """Why an inequality with letters is not settled: dividing by a needs the sign of a."""
    names = [name for name in right.values if (right.values[name] > 0) != (wrong.values[name] > 0)]
    shown = names[:1] if len(names) == 1 else list(right.values)
    values = [", ".join(f"{name} = {value_text(one.values[name])}" for name in shown) for one in (right, wrong)]
    return (
        f"it is right for {values[0]} but not for {values[1]}; pass the signs of the letters in given, "
        f"such as '{(names or shown)[0]} < 0'"
    )


def _solved_sides(step: RelationStep) -> List[Tuple[str, str]]:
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


def _bare(text: str) -> str:
    text = text.strip()
    return text[1:-1].strip() if text.startswith("(") and text.endswith(")") else text


def _listed(names: Sequence[str]) -> str:
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else list(names))
