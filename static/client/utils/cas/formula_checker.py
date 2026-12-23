"""Checking the steps of a rearranged formula, which has several letters (check_steps).

v = u + a*t to t = (v - u)/a is checked for one letter, the one the last step solves for (t).
The other letters get sample values, and relation_checker compares the steps as equations in t.

With every letter positive a right step has the same solutions for all samples, so a
difference there is a mistake. The letters of most formulas are lengths, masses and times,
and r = sqrt(A/pi) is right for them though A = pi*r^2 also holds for -r: steps that agree
for positive letters and differ for others are undecided, with the condition to pass.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

from utils.cas.equivalence import EQUIVALENT, NOT_EQUIVALENT, UNDECIDED, value_text
from utils.cas.formula_doubts import (
    FunctionCalls,
    brought_in,
    degrees_meant,
    glued_product,
    letters_changed,
    listed,
    swapped_letters,
    written_parts,
)
from utils.cas.formula_samples import FormulaSamples, Sample, solved_sides
from utils.cas.misread_names import glued_names, misread_pair, variables_in
from utils.cas.relation_input import Given, Refused, RelationStep, names_of
from utils.cas.step_records import GAINS, LOSES, full_result, undecided
from utils.cas.step_relations import Relation, relations_of

# Letters that are unknowns when several of them appear, not constants of a formula
_UNKNOWNS = {"x", "y", "z"}
_WRONG = (NOT_EQUIVALENT, LOSES, GAINS)
_NUMBER = re.compile(r"(?<![\w.])(?:\d+\.?\d*|\.\d+)")
_DIVISOR = re.compile(r"/\s*(\((?:[^()]|\([^()]*\))*\)|[A-Za-z_]\w*)")


class FormulaChecker:
    """The verdicts on steps with several letters.

    Args:
        steps: the steps, prepared.
        given: the facts passed in given.
        check: check_steps with other facts, for values that leave one letter.
    """

    def __init__(self, steps: Sequence[RelationStep], given: Given, check: Callable[[Given], Dict[str, Any]]) -> None:
        self._steps = list(steps)
        self.target = self._solved_letter()
        used = [float(text) for step in self._steps for part in written_parts(step) for text in _NUMBER.findall(part)]
        self._samples = FormulaSamples(self._steps, self.target, given, used, check)
        self._others = self._samples.others
        self._calls = FunctionCalls(self._steps)
        for condition in self._samples.conditions:
            if isinstance(condition, Relation) and condition.signs == ("=",) and len(names_of(condition)) > 1:
                raise Refused(
                    f"the equation {' = '.join(condition.parts)} in given has several letters; solve it for one of "
                    "them, such as 'y = 10 - x'."
                )

    # ----- the letters --------------------------------------------------------------------

    def _solved_letter(self) -> str:
        """The letter of step 1 that the last step has alone on a side, or the last step that has
        one; else a letter of every step, x or y when it is one."""
        for step in reversed(self._steps):
            alone = [name for name, _ in solved_sides(step) if name in self._steps[0].variables]
            if alone:
                return str(alone[0])
        shared: Set[str] = set(self._steps[0].variables)
        for step in self._steps:
            shared &= set(step.variables)
        names = sorted(shared or self._steps[0].variables)
        return next((name for name in ("x", "y") if name in names), names[0])

    # ----- the verdicts -------------------------------------------------------------------

    def result(self) -> Dict[str, Any]:
        """What check_steps returns for these steps."""
        misread = self._misread()
        if misread is not None:
            return misread
        if self._calls.several:
            return self._all_undecided(self._calls.reason)
        numbers = range(2, len(self._steps) + 1)
        samples = [] if all(brought_in(self._steps, number) for number in numbers) else self._samples.positive()
        if not samples:
            return self._not_compared()
        if all(sample.result["verdict"] == EQUIVALENT for sample in samples):
            return self._right(samples[0])
        shown = next((one for one in samples if one.result["verdict"] == NOT_EQUIVALENT), None)
        if shown is None:
            shown = next(one for one in samples if one.result["verdict"] != EQUIVALENT)
        elif self._has_inequalities():
            for other in self._samples.mixed():
                if other.result["verdict"] == EQUIVALENT:
                    return self._all_undecided(_depends_on_signs(other, shown))
        records = [self._doubted(self._record(record, shown), shown) for record in shown.result["steps"]]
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

    def _doubted(self, record: Dict[str, Any], sample: Sample) -> Dict[str, Any]:
        """The record, undecided when the step differs for a reason that is no mistake."""
        number = record["step"]
        if record["verdict"] not in _WRONG:
            return record
        doubt = self._calls.reason or swapped_letters(self._steps[number - 2], self._steps[number - 1])
        if not doubt and (brought_in(self._steps, number) or not self._left_out_do_not_matter(number, sample)):
            doubt = letters_changed(self._steps, number)
        doubt = doubt or degrees_meant(self._steps)
        return dict(undecided(number, doubt)) if doubt else record

    def _left_out_do_not_matter(self, number: int, sample: Sample) -> bool:
        """Whether the letters step number lacks cancel out, as m in m*g*h = m*v^2/2: then no value
        put in for them explains a difference."""
        gone = set(self._steps[number - 2].variables) - set(self._steps[number - 1].variables)
        if self.target in gone or not gone:
            return False
        changed = dict(sample.values)
        for index, name in enumerate(sorted(gone)):
            changed[name] *= 1.25 + index / 4  # not all in proportion: V/R stays the same then
        result = self._samples.compared(changed, [])
        before = self._samples.compared(sample.values, [])
        return result is not None and before is not None and result["solutions"] == before["solutions"]

    def _with_system(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """The records, undecided where a step may be the second equation of a system: x + y = 5,
        x - y = 1, 2x = 6 are no mistake, but each is no rewrite of the one before. A later step
        that lacks a letter shows it."""
        left_out = [
            record["step"]
            for record in records
            if record["verdict"] == UNDECIDED and letters_changed(self._steps, record["step"])
        ]
        advice = (
            "if it is another equation of a system, solve that with solve_system_of_equations, and check the steps "
            "for each unknown with what the others stand for in given"
        )
        return [
            dict(undecided(record["step"], f"it is no rewrite of the step before ({record['reason']}); {advice}"))
            if record["verdict"] in _WRONG and left_out and record["step"] < max(left_out)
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
            reason = reason or glued_product(previous, step)
            if not reason and unread.problem:
                reason = f"step {unread.number}: {unread.problem}"
            records.append(undecided(step.number, reason) if reason else {})
        if not any(records):
            return None
        left = "the other steps were not compared, because a step beside them cannot be read"
        filled = [record or undecided(index + 2, left) for index, record in enumerate(records)]
        return dict(full_result(filled, UNDECIDED, None, None, "", []))

    def _not_compared(self) -> Dict[str, Any]:
        """The result when no sample values make step 1 true."""
        nothing = "no sample values were found for which the steps can be compared; pass values or conditions in given"
        numbers = [step.number for step in self._steps[1:]]
        records = [undecided(number, letters_changed(self._steps, number) or nothing) for number in numbers]
        return dict(full_result(records, UNDECIDED, None, None, "", []))

    def _all_undecided(self, reason: str) -> Dict[str, Any]:
        records = [undecided(step.number, reason) for step in self._steps[1:]]
        return dict(full_result(records, UNDECIDED, None, None, "", []))

    def _record(self, record: Dict[str, Any], sample: Sample) -> Dict[str, Any]:
        """A step's record for one sample, as the record for the formula."""
        number = record["step"]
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

    def _with_signs(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """The records, undecided where a step differs for some negative values."""
        differing = self._differing(self._samples.mixed())
        if not differing:
            return records
        condition = ", ".join(f"'{name} > 0'" for name in self._enough_positive())
        reason = (
            "it follows when the letters are positive, but not for all numbers; if that is meant, pass "
            f"[{condition}] in given"
        )
        return [undecided(record["step"], reason) if record["step"] in differing else record for record in records]

    def _enough_positive(self) -> List[str]:
        """The letters that have to be positive: one when that is enough, else all that may be negative."""
        free = [name for name in [self.target] + self._others if self._samples.range_of(name)[0] < 0]
        first = [name for name in free if name != self.target] if self._has_inequalities() else [self.target]
        for name in [name for name in first if name in free][:3]:
            samples = self._samples.mixed(frozenset({name}))
            if samples and not self._samples.out_of_time() and not self._differing(samples):
                return [name]
        return free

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
        notes = [f"Checked for {self.target}, with sample values for {listed(self._others)}."]
        assumed = [f"{divisor} != 0" for divisor in self._new_divisors()]
        assumed += [text for text in excluded if text not in assumed]
        if assumed:
            notes.append("Assumes " + " and ".join(assumed) + ".")
        return notes

    def _new_divisors(self) -> List[str]:
        """The factors the steps divide by that step 1 does not, when they have other letters only."""
        found: List[str] = []
        known = {factor for part in written_parts(self._steps[0]) for factor in _divided_by(part)}
        for step in self._steps[1:]:
            for factor in [factor for part in written_parts(step) for factor in _divided_by(part)]:
                names = variables_in(factor)
                if names and self.target not in names and factor not in known and factor not in found:
                    if not self._cannot_be_zero(factor, names):
                        found.append(factor)
        return found

    def _cannot_be_zero(self, factor: str, names: Sequence[str]) -> bool:
        """Whether given says so: r != 0, or every letter of a sum or product is above 0."""
        for condition in self._samples.conditions:
            if isinstance(condition, Relation) and condition.signs == ("!=",):
                if {part.strip() for part in condition.parts} == {factor, "0"}:
                    return True
        ranges = [self._samples.range_of(name) for name in names]
        return "-" not in factor and all(low >= 0 for low, _ in ranges)

    def _dropped_factors(self) -> Dict[str, Sample]:
        """The letters a step leaves out with a factor that may be 0 (a*x = a*y gives x = y unless
        a = 0), and for each a sample in which it is: 0 or a number of the step, for y - 5."""
        found: Dict[str, Sample] = {}
        values = self._samples.draw(0, False)
        for previous, step in zip(self._steps, self._steps[1:]):
            for name in set(previous.variables) - set(step.variables) - {self.target}:
                low, high = self._samples.range_of(name)
                numbers = [float(text) for part in written_parts(previous) for text in _NUMBER.findall(part)][:3]
                for value in [0.0] + numbers + [-number for number in numbers]:
                    if values is None or name in found or not (low < value < high) or self._samples.out_of_time():
                        continue
                    zero = {**values, name: value}
                    result = self._samples.compared(zero, [])
                    if result is not None and result["verdict"] == NOT_EQUIVALENT:
                        found[name] = Sample(zero, result)
        return found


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


def _bare(text: str) -> str:
    text = text.strip()
    return text[1:-1].strip() if text.startswith("(") and text.endswith(")") else text
