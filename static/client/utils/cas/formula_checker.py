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
    angle_range,
    brought_in,
    degrees_meant,
    glued_product,
    letters_changed,
    listed,
    swapped_letters,
    written_parts,
)
from utils.cas.formula_samples import FormulaSamples, Sample, solved_sides
from utils.cas.misread_names import glued_doubts, glued_names, misread_pair, variables_in
from utils.cas.relation_input import Given, Refused, RelationStep, names_of
from utils.cas.step_records import GAINS, LOSES, full_result, undecided
from utils.cas.step_relations import Relation, relations_of

# Letters that are unknowns when several of them appear, not constants of a formula
_UNKNOWNS = {"x", "y", "z"}
# The advice for one unknown, whose interval would come from the sample values
_OWN_INTERVAL = "pass the interval that is meant in given"
_WRONG = (NOT_EQUIVALENT, LOSES, GAINS)
_NUMBER = re.compile(r"(?<![\w.])(?:\d+\.?\d*|\.\d+)")
# A letter raised to a power, or alone in a logarithm; and a value at which its logarithm is negative
_BASE = r"(?<![\w.])%s\s*\^|\b(?:ln|log|log10|log2)\(\s*%s\s*\)"
_BELOW_ONE = 0.45
_DIVISOR = re.compile(r"/\s*(\((?:[^()]|\([^()]*\))*\)|[A-Za-z_]\w*)")


class FormulaChecker:
    """The verdicts on steps with several letters.

    Args:
        steps: the steps, prepared.
        given: the facts passed in given.
        check: check_steps with other facts, for values that leave one letter.
    """

    def __init__(
        self, steps: Sequence[RelationStep], given: Given, check: Callable[[Given, float], Dict[str, Any]]
    ) -> None:
        self._steps = list(steps)
        self.target = self._solved_letter()
        used = [float(text) for step in self._steps for part in written_parts(step) for text in _NUMBER.findall(part)]
        self._samples = FormulaSamples(self._steps, self.target, given, used, check, self.target in _UNKNOWNS)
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
        one; else a letter of every step, x or y when it is one, as always in an inequality:
        |x - a| < b is about x."""
        everywhere = [name for name in ("x", "y") if all(name in step.variables for step in self._steps)]
        if everywhere and self._has_inequalities():
            solved = [name for step in reversed(self._steps) for name, _ in solved_sides(step)]
            return next((name for name in solved if name in everywhere), everywhere[0])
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
        samples = self._samples.positive(self.target in _UNKNOWNS and self._has_inequalities())
        if not samples:
            return self._not_compared()
        if all(sample.result["verdict"] == EQUIVALENT for sample in samples):
            return self._right(samples[0])
        shown = next((one for one in samples if one.result["verdict"] == NOT_EQUIVALENT), None)
        if shown is None:
            shown = next(one for one in samples if one.result["verdict"] != EQUIVALENT)
        elif self._has_inequalities():
            compared = samples + self._samples.mixed(count=8)
            right = [one for one in compared if one.result["verdict"] == EQUIVALENT]
            divisors = self._new_divisors()
            # One that agrees may do so by chance: x/2 + y/3 < 1 and 2x + 3y < 6 for y = 1.2
            if len(right) > 1 or any(divisors or _signs_differ(one, shown) for one in right):
                return self._all_undecided(_depends_on_signs(right[0], shown, divisors, self._bases()))
        return self._wrong(shown)

    def _wrong(self, shown: Sample) -> Dict[str, Any]:
        """The result when the steps differ for a sample."""
        records = [self._doubted(self._record(record, shown), shown) for record in shown.result["steps"]]
        return self._whole(self._with_system(records), shown, [])

    def _right(self, sample: Sample) -> Dict[str, Any]:
        """The result when the steps agree for positive letters: what else they need."""
        zeros = self._zero_factors()
        unknown = next((text for text in zeros if {text.split(" != ")[0], self.target} <= _UNKNOWNS), None)
        if unknown is not None:  # x*y = 0 does not give x = 0
            shown = zeros[unknown]
            return self._whole([self._record(record, shown) for record in shown.result["steps"]], shown, [])
        records = [self._record(record, sample) for record in sample.result["steps"]]
        turned = self._wrong_below_one()
        if turned is not None:
            return self._all_undecided(_depends_on_signs(sample, turned, self._new_divisors(), self._bases()))
        mixed = self._samples.mixed()
        differing = self._differing(mixed)
        if differing:
            names = self._enough_positive()
            if not names:
                wrong = next(one for one in mixed if self._differing([one]))
                if self._has_inequalities():
                    return self._all_undecided(_depends_on_signs(sample, wrong, self._new_divisors(), []))
                return self._wrong(wrong)
            condition = ", ".join(f"'{name} > 0'" for name in names)
            reason = (
                "it follows when the letters are positive, but not for all numbers; if that is meant, pass "
                f"[{condition}] in given"
            )
            records = [undecided(one["step"], reason) if one["step"] in differing else one for one in records]
        return self._whole(records, sample, list(zeros))

    def _bases(self) -> List[str]:
        """The letters whose logarithm changes sign at 1, a in a^x and in ln(a), those first by
        whose logarithm a step divides."""
        text = " ".join(part for step in self._steps for part in written_parts(step))
        found = [name for name in self._others if re.search(_BASE % (name, name), text)]
        return sorted(found, key=lambda name: not re.search(r"/\s*(?:ln|log|log10|log2)\(\s*%s\s*\)" % name, text))

    def _wrong_below_one(self) -> Optional[Sample]:
        """A sample with a base between 0 and 1 for which an inequality turns: a^x > b."""
        for name in self._bases() if self._has_inequalities() else []:
            values = self._samples.draw(0, False)
            low, high = self._samples.range_of(name)
            if values is None or not (low < _BELOW_ONE < high) or self._samples.out_of_time():
                continue
            values[name] = _BELOW_ONE
            result = self._samples.compared(values, [])
            if result is not None and result["verdict"] == NOT_EQUIVALENT:
                return Sample(values, result)
        return None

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
        glued = glued_doubts(self._steps[number - 2], self._steps[number - 1])
        doubt = doubt or degrees_meant(self._steps) or (glued[0].reason if glued else "")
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
            "for each unknown with what the others stand for in given, without the equation that says so"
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
            shared = set(previous.variables) & set(step.variables)
            glued = [one for one in glued_names(previous, step) if one.name not in shared]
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
        if _OWN_INTERVAL in str(shown.get("reason", "")):
            meant = angle_range(self._steps, self.target)
            advice = (
                f"pass the angle that is meant in given, such as '{meant}'" if meant else "pass its interval in given"
            )
            shown["reason"] = f"{shown['reason'].split(_OWN_INTERVAL)[0]}{advice}"
        if str(shown.get("note", "")).startswith("the numbers are rounded"):
            shown["note"] = "the numbers are rounded"
        elif "drops" in str(shown.get("note", "")) and where:
            shown["note"] = f"with {where}, it {shown['note']}"
        return shown

    def _names_near(self, number: int) -> List[str]:
        names = set(self._steps[0].variables + self._steps[number - 2].variables + self._steps[number - 1].variables)
        return [name for name in self._others if name in names]

    def _enough_positive(self) -> List[str]:
        """The letters that have to be positive: one when that is enough, else all that may be
        negative; [] when that does not settle it either."""
        free = [name for name in [self.target] + self._others if self._samples.range_of(name)[0] < 0]
        first = [name for name in free if name != self.target] if self._has_inequalities() else [self.target]
        for name in [name for name in first if name in free][:3]:
            samples = self._samples.mixed(frozenset({name}))
            if samples and not self._samples.out_of_time() and not self._differing(samples):
                return [name]
        return [] if self._differing(self._samples.mixed(frozenset(free))) else free

    @staticmethod
    def _differing(samples: Sequence[Sample]) -> Set[int]:
        """The steps that are wrong in some sample that does not end right. A step that has no real
        value there, ln(a) - ln(b) for ln(a/b), is not counted, nor are the steps after it."""
        found: Set[int] = set()
        for sample in samples:
            for record in sample.result["steps"] if sample.result["verdict"] != EQUIVALENT else []:
                if record["verdict"] == UNDECIDED:
                    break
                if record["verdict"] in _WRONG:
                    found.add(record["step"])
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
        assumed += [text for text in excluded if text not in assumed and not _same_difference(text, assumed)]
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
            if isinstance(condition, Relation) and condition.signs in (("!=",), ("<",), (">",)):
                if {part.strip() for part in condition.parts} == {factor, "0"}:
                    return True
        ranges = [self._samples.range_of(name) for name in names]
        return "-" not in factor and all(low >= 0 for low, _ in ranges)

    def _zero_factors(self) -> Dict[str, Sample]:
        """What the steps divide by without showing it, as "a != 0" for a*x = a*y to x = y and
        "a != b" for (a - b)*x = a^2 - b^2 to x = a + b, each with a sample in which it is 0."""
        found: Dict[str, Sample] = {}
        values = self._samples.draw(0, False)
        if values is None or self._samples.hold_for_every_target(values):
            return found
        parts = [part for step in self._steps[:-1] for part in written_parts(step)]
        numbers = sorted({float(text) for part in parts for text in _NUMBER.findall(part)})[:4]
        for index, name in enumerate(self._others):
            low, high = self._samples.range_of(name)
            tried = [(value, value_text(value)) for value in [0.0] + numbers + [-number for number in numbers]]
            tried += [(values[other], other) for other in self._others[:index]]
            for value, text in tried:
                zero = {**values, name: value}
                if not low < value < high or not self._samples.hold_for_every_target(zero):
                    continue
                result = None if self._samples.out_of_time() else self._samples.compared(zero, [])
                if result is not None and result["verdict"] == NOT_EQUIVALENT:
                    found[f"{name} != {text}"] = Sample(zero, result)
        return found


def _divided_by(part: str) -> List[str]:
    """The factors part is divided by: 2*pi*r gives r, m*c^2 gives m and c, (a - b) gives a - b."""
    found: List[str] = []
    for text in _DIVISOR.findall(part):
        divisor = _bare(text)
        factors = [divisor] if "(" in divisor or re.search(r"[-+/]", divisor) else divisor.split("*")
        found += [factor.split("^")[0].strip() if len(factors) > 1 else factor.strip() for factor in factors]
    return found


def _same_difference(text: str, assumed: Sequence[str]) -> bool:
    """Whether "a != c" is among assumed as "a - c != 0"."""
    first, second = text.split(" != ")
    shown = {one.replace(" ", "") for one in assumed}
    return f"{first}-{second}!=0" in shown or f"{second}-{first}!=0" in shown


def _signs_differ(first: Sample, second: Sample) -> List[str]:
    """The letters that are positive in one sample only."""
    return [name for name in first.values if (first.values[name] > 0) != (second.values[name] > 0)]


def _depends_on_signs(right: Sample, wrong: Sample, divisors: Sequence[str], bases: Sequence[str]) -> str:
    """Why an inequality with letters is not settled: dividing by a needs the sign of a, and
    dividing by ln(a) whether a is above 1."""
    names = _signs_differ(right, wrong)
    turned = [name for name in bases if (right.values[name] > 1) != (wrong.values[name] > 1)]
    if turned and not names:
        name = turned[0]
        values = [f"{name} = {value_text(one.values[name])}" for one in (right, wrong)]
        return f"it is right for {values[0]} but not for {values[1]}; pass '{name} > 1' or '{name} < 1' in given"
    shown = names[:1] if len(names) == 1 else list(right.values)
    values = [", ".join(f"{name} = {value_text(one.values[name])}" for name in shown) for one in (right, wrong)]
    advice = "pass the condition on the letters that is meant in given, such as 'a < b'"
    if names:
        advice = f"pass the signs of the letters in given, such as '{names[0]} < 0'"
    if divisors:
        advice = f"pass the sign of what it is divided by in given, such as '{divisors[0]} > 0' or '{divisors[0]} < 0'"
    return f"it is right for {values[0]} but not for {values[1]}; {advice}"


def _bare(text: str) -> str:
    text = text.strip()
    return text[1:-1].strip() if text.startswith("(") and text.endswith(")") else text
