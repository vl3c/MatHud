"""Checking a derivation made of equations and inequalities in one unknown (check_steps).

Each step's real solutions are found (solution_sets) and compared with those of the step
before. A step that keeps them is equivalent; one that only drops numbers which never solved
step 1 is right too (rejecting an extraneous root); one that adds solutions "gains" them, and
is right only when a later step drops them again; one that drops a solution of step 1 "loses"
it. A verdict against a step always names a number that solves one step and not the other.

After a wrong step the later ones are judged on their own: its solutions become the
reference. What the difference may owe to a convention, not to a mistake (rounded decimals,
log for log10, degrees, one turn of a trig equation), is said instead of called wrong.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

from utils.cas.convention_doubts import ConventionDoubts
from utils.cas.equivalence import EQUIVALENT, NOT_EQUIVALENT, UNDECIDED, distinct_value_texts, value_text
from utils.cas.misread_names import glued_names, misread_pair, variables_in, with_name_note
from utils.cas.relation_input import (
    Given,
    Refused,
    RelationStep,
    names_of,
    parse_given,
    prepare,
    solutions_of,
)
from utils.cas.relation_readings import Clock, SignReading, Unreadable
from utils.cas.rounded_steps import CUT_OFF, LIKELY, Rounding, rounding_between
from utils.cas.solution_sets import (
    AnySet,
    Cell,
    Comparison,
    Notation,
    PieceSet,
    Reach,
    StepSet,
    cells_of,
    pieces_of,
    point_text,
    set_text,
    six_digits,
    witness,
)
from utils.cas.step_relations import (
    Group,
    Statement,
    relations_of,
    with_parts,
    with_signs_turned,
)

LOSES = "loses_solutions"
GAINS = "gains_solutions"

NUMERIC = "numeric"
NEITHER = "none"

# Time for the solution sets of one derivation, seconds
TIME_LIMIT_S = 15.0

_DECIMAL = re.compile(r"\d\.\d")
_NO_SOLUTION_NOTE = "neither step has a real solution, so this does not check the algebra between them"
_ALL_SOLUTIONS_NOTE = "both steps hold for every real number, so this does not check the algebra between them"


class Reference(NamedTuple):
    """What the next step may keep: solutions, those of step (step 1, or the last wrong step),
    and unrounded, the same ones as the steps had them before a step rounded them."""

    solutions: AnySet
    step: RelationStep
    unrounded: Tuple[AnySet, ...] = ()


class RelationChecker:
    """The verdicts on one derivation; result() is what check_steps returns for it."""

    def __init__(self, texts: Sequence[str], statements: Sequence[Statement], given: Given) -> None:
        self._clock = Clock(TIME_LIMIT_S)
        self._given = given
        self._conditions = [with_parts(condition, given.put_into) for condition in given.conditions]
        self.steps = [
            RelationStep(index + 1, text, statement) for index, (text, statement) in enumerate(zip(texts, statements))
        ]
        for step in self.steps:
            prepare(step, given)
        self._refuse_side_computations()
        self.variable = self._unknown()
        self._allowed: Optional[StepSet] = None
        self._reach = Reach()
        self._notation = Notation()
        if self.variable is not None:
            self._solve_all(self.variable)

    # ----- reading the steps --------------------------------------------------------------

    def _refuse_side_computations(self) -> None:
        """D = 1 among steps about x breaks the chain; the discriminant belongs in given."""
        readable = [step for step in self.steps if step.variables]
        if not readable or any(step.glued for step in self.steps):
            return
        main = readable[0].variables
        for step in readable[1:]:
            if len(step.variables) == 1 and not set(step.variables) & set(main):
                name = step.variables[0]
                if any(name in other.variables for other in self.steps if other is not step):
                    continue
                raise Refused(
                    f"step {step.number} is about {name}, the steps before about {' and '.join(main)}; leave side "
                    f"computations out of steps (pass a value for {name} in given)."
                )

    def _unknown(self) -> Optional[str]:
        """The one letter of the derivation (any name when there is none), or None for several."""
        names = {name for step in self.steps for name in step.variables}
        names |= {name for condition in self._conditions for name in names_of(condition)}
        if len(names) > 1:
            return None
        return names.pop() if names else "x"

    def _solve_all(self, variable: str) -> None:
        low, high = self._allowed_range(variable) if self._conditions else (-math.inf, math.inf)
        self._reach = Reach.of([step.statement for step in self.steps if not step.problem], variable, low, high)
        constants: List[Tuple[float, str]] = []
        for step in self.steps:
            if step.problem or step.bare:
                continue
            try:
                step.solutions = StepSet(step.statement, variable, self._reach, self._clock)
                constants += step.solutions.constants
            except Unreadable as error:
                step.problem = str(error)
        self._notation = Notation(constants, any(_DECIMAL.search(step.text) for step in self.steps))

    def _allowed_range(self, variable: str) -> Tuple[float, float]:
        """The least and greatest number the conditions in given allow."""
        try:
            self._allowed = StepSet(Group("and", tuple(self._conditions)), variable, Reach(), self._clock)
        except Unreadable as error:
            raise Refused(f"the conditions in given cannot be used: {error}.") from None
        cells = cells_of(self._allowed.breakpoints, (), None)
        allowed = pieces_of([cell for cell in cells if self._allowed.holds(cell)])
        if not allowed:
            raise Refused(f"no {variable} satisfies the conditions in given.")
        return allowed[0].lower, allowed[-1].upper

    # ----- the verdicts -------------------------------------------------------------------

    def result(self) -> Dict[str, Any]:
        if self.variable is None:
            records = [
                self._several_letters(self.steps[index - 1], self.steps[index]) for index in range(1, len(self.steps))
            ]
            return _result(records, UNDECIDED, None, None, "", [])
        records = []
        previous: Optional[RelationStep] = self.steps[0] if self.steps[0].solutions is not None else None
        reference = Reference(solutions_of(previous), previous) if previous is not None else None
        for index in range(1, len(self.steps)):
            step = self.steps[index]
            unread = misread_pair(self.steps[index - 1], step)
            if previous is None or reference is None or step.solutions is None or unread:
                records.append(_undecided(step, unread or self._problem_text(self.steps[index - 1], step)))
                if step.solutions is not None and previous is None:
                    previous, reference = step, Reference(step.solutions, step)
                continue
            record, reference = self._judge(previous, step, reference)
            records.append(record)
            previous = step
        return self._overall(records, previous, reference)

    def _several_letters(self, previous: RelationStep, step: RelationStep) -> Dict[str, Any]:
        reason = misread_pair(previous, step)
        if not reason:
            glued = glued_names(previous, step)
            reason = glued[0].reason if glued else ""
        if not reason:
            names = sorted({name for one in self.steps for name in one.variables})
            reason = (
                f"the steps have several letters ({', '.join(names)}); equations are checked in one unknown, "
                "so pass the values of the others in given, such as 'a = 2'"
            )
        return _undecided(step, reason)

    @staticmethod
    def _problem_text(previous: RelationStep, step: RelationStep) -> str:
        unread = step if step.problem else previous
        return f"step {unread.number}: {unread.problem}" if unread.problem else "the step before could not be checked"

    def _compare(self, before: AnySet, after: StepSet, reference: AnySet) -> Comparison:
        preferred = [value for value, _ in self._notation.constants]
        return Comparison(before, after, reference, self._allowed, before.window or after.window, preferred)

    def _judge(
        self, previous: RelationStep, step: RelationStep, reference: Reference
    ) -> Tuple[Dict[str, Any], Reference]:
        """(the record of a step, the reference for the next one)."""
        before, after = solutions_of(previous), solutions_of(step)
        found = self._compare(before, after, reference.solutions)
        record: Dict[str, Any] = {"step": step.number}
        if not found.lost and not found.gained and not found.unclear:
            return self._same_set(record, previous, step, found), reference
        rounded = self._judge_rounding(record, previous, step, found, reference)
        if rounded is not None:
            return rounded
        if not found.new and not found.lost_from_reference and not found.unclear:
            result = dict(record, verdict=EQUIVALENT, method=NUMERIC)
            if found.lost:
                result["note"] = f"drops {self._text(found.lost)}, which does not solve step 1"
            return result, reference
        if not found.new and not found.lost_from_reference:
            return _undecided(step, "the solutions are too close to tell apart"), reference
        doubts = ConventionDoubts(
            str(self.variable), self._given, self._allowed, self._reach, self._clock, self._notation
        )
        doubt = doubts.explain(previous, step, found)
        if doubt:
            meant = doubts.reference_after(doubt, reference.step)
            return _undecided(step, doubt), Reference(meant, reference.step) if meant is not None else reference
        wrong = self._wrong(record, previous, step, found)
        return wrong, (Reference(after, step) if found.lost_from_reference else reference)

    def _judge_rounding(
        self,
        record: Dict[str, Any],
        previous: RelationStep,
        step: RelationStep,
        found: Comparison,
        reference: Reference,
    ) -> Optional[Tuple[Dict[str, Any], Reference]]:
        """The verdict on a step that differs only by rounding: from the step before, or, after
        rounded steps, from the solutions that one of those rounded (1/f = 0.167 to f = 6).
        None when rounding does not explain it."""
        result = dict(record, verdict=EQUIVALENT, method=NUMERIC)
        attempts = [found]
        for exact in reference.unrounded:
            one = self._compare(exact, solutions_of(step), exact)
            if not (one.lost or one.gained or one.unclear):
                return dict(result, note="it is right with unrounded numbers"), reference._replace(solutions=exact)
            attempts.append(one)
        roundings = [self._rounding(step, one) for one in attempts]
        explained = [one for one in roundings if one is not None]
        for kind, moved in explained:
            if kind.kind not in (CUT_OFF, LIKELY):
                first = reference.unrounded or (reference.solutions,)
                unrounded = first + ((solutions_of(previous),) if reference.unrounded else ())
                return dict(result, note=self._rounding_note(kind)), Reference(moved, reference.step, unrounded)
        if explained:
            return _undecided(step, self._close_reason(explained[0][0])), reference
        return None

    def _same_set(
        self, record: Dict[str, Any], previous: RelationStep, step: RelationStep, found: Comparison
    ) -> Dict[str, Any]:
        result = dict(record, verdict=EQUIVALENT, method=NUMERIC)
        if not found.before:
            if step.statement == Group("or", ()):
                return result
            before, after = solutions_of(previous), solutions_of(step)
            if not (before.exact or after.exact or _proportional(previous, step, str(self.variable))):
                return _undecided(step, "no real solution was found in either step, so there is nothing to compare")
            result["note"] = _NO_SOLUTION_NOTE
        elif found.covers_everything and step.statement != Group("and", ()):
            result["note"] = _ALL_SOLUTIONS_NOTE
        called = [misspelling for misspelling in previous.glued + step.glued if misspelling.call]
        if called:
            result = with_name_note(result, called)
        return result

    def _wrong(
        self, record: Dict[str, Any], previous: RelationStep, step: RelationStep, found: Comparison
    ) -> Dict[str, Any]:
        """A step with a number that solves only one of the two steps."""
        lost, gained = self._beyond_rounding(step, found.lost_from_reference, found.new)
        verdict = NOT_EQUIVALENT if lost and gained else LOSES if lost else GAINS
        parts: List[str] = []
        if lost:
            parts.append(self._witness_text(lost, previous, step))
        if gained:
            parts.append(self._witness_text(gained, step, previous))
        hint = self._hint(verdict, previous, step)
        reason = "; ".join(parts + ([hint] if hint else []))
        result = dict(record, verdict=verdict, method=NUMERIC, reason=reason)
        if lost:
            result["lost"] = self._text(lost)
        if gained:
            result["gained"] = self._text(gained)
        return result

    def _overall(
        self, records: List[Dict[str, Any]], last: Optional[RelationStep], reference: Optional[Reference]
    ) -> Dict[str, Any]:
        wrong = [record["step"] for record in records if record["verdict"] in (NOT_EQUIVALENT, LOSES)]
        verdicts = [record["verdict"] for record in records]
        ending = ""
        extra: List[Cell] = []
        if last is not None and last.solutions is not None and reference is not None:
            final = Comparison(
                last.solutions, last.solutions, reference.solutions, self._allowed, last.solutions.window
            )
            extra = [cell for cell in final.before if cell not in final.reference]
        gained = max([index for index, one in enumerate(verdicts) if one == GAINS], default=len(verdicts))
        if not wrong and extra and gained < len(verdicts) and UNDECIDED not in verdicts[gained:]:
            wrong = [records[gained]["step"]]
            ending = (
                f"The last step still has {self._text(extra)}, which does not solve step 1: "
                "check the solutions in step 1 and drop the extra ones."
            )
        verdict = NOT_EQUIVALENT if wrong else UNDECIDED if UNDECIDED in verdicts else EQUIVALENT
        if verdict == EQUIVALENT and GAINS in verdicts:
            ending = "The last step has exactly the solutions of step 1."
        return _result(records, verdict, wrong[0] if wrong else None, self._first_solutions(), ending, self._notes())

    # ----- what else may explain a difference ---------------------------------------------

    def _rounding(self, step: RelationStep, found: Comparison) -> Optional[Tuple[Rounding, AnySet]]:
        """(the rounding that explains step, the reference set with its ends rounded too), or None.
        The exact values may be the step before's, or those of its solutions that solve step 1."""
        variable = str(self.variable)
        written = pieces_of(found.after)
        reference = pieces_of(found.reference)
        for exact in (pieces_of(found.before), reference):
            rounding = rounding_between(exact, written, self._earlier(step), step.statement, variable)
            if rounding is not None:
                return rounding, PieceSet([rounding.moved(piece) for piece in reference])
        return None

    def _earlier(self, step: RelationStep) -> List[Statement]:
        return [one.statement for one in self.steps[: step.number - 1] if one.solutions is not None]

    def _beyond_rounding(
        self, step: RelationStep, lost: List[Cell], gained: List[Cell]
    ) -> Tuple[List[Cell], List[Cell]]:
        """lost and gained without the solutions that are only written rounded: e^x = 3x to
        x = 0.619 loses 1.512, not 0.61906 as well."""
        pairs = [
            (one, other)
            for one in lost
            for other in gained
            if one.is_point
            and other.is_point
            and rounding_between(
                pieces_of([one]), pieces_of([other]), self._earlier(step), step.statement, str(self.variable)
            )
        ]
        left = [cell for cell in lost if cell not in [one for one, _ in pairs]]
        new = [cell for cell in gained if cell not in [other for _, other in pairs]]
        return (left, new) if left or new else (lost, gained)

    def _rounding_note(self, rounding: Rounding) -> str:
        exact, written = rounding.ends[0]
        exact_text, _ = distinct_value_texts(exact, written)
        return f"the numbers are rounded ({exact_text} is written as {self._point(written)})"

    def _close_reason(self, rounding: Rounding) -> str:
        exact, written = rounding.ends[0]
        if rounding.kind == LIKELY:
            exact_text, written_text = distinct_value_texts(exact, written)
            return f"{written_text} looks like {exact_text} rounded; if it is, write ≈"
        return (
            f"{self._point(written)} is close to the solution {value_text(six_digits(exact))} but not rounded from it; "
            "round to the nearest digit"
        )

    # ----- text ---------------------------------------------------------------------------

    def _hint(self, verdict: str, previous: RelationStep, step: RelationStep) -> str:
        first, second = relations_of(previous.statement), relations_of(step.statement)
        ordered = all(sign not in ("=", "!=") for relation in first + second for sign in relation.signs)
        if first and second and ordered:
            return self._turned_sign_hint(previous, step)
        if verdict == LOSES:
            return "dividing by something that can be 0, or keeping only one of several roots, loses solutions"
        if verdict == GAINS:
            return "squaring, or multiplying by the unknown, can add solutions; the extra ones must be dropped"
        return ""

    def _turned_sign_hint(self, previous: RelationStep, step: RelationStep) -> str:
        try:
            turned = StepSet(with_signs_turned(step.statement), str(self.variable), self._reach, self._clock)
        except Unreadable:
            return ""
        found = self._compare(solutions_of(previous), turned, solutions_of(previous))
        if found.lost or found.gained or found.unclear:
            return ""
        return "multiplying or dividing by a negative number turns the inequality sign"

    def _witness_text(self, cells: Sequence[Cell], holds: RelationStep, fails: RelationStep) -> str:
        """ "x = -1 solves step 2 but not step 1 (there sqrt(x+2) = 1 and x = -1)"."""
        cell = next((one for one in cells if one.is_point), cells[0])
        point = witness(cell)
        text = f"{self.variable} = {self._point(point)} solves step {holds.number} but not step {fails.number}"
        return text + self._values_there(fails, point)

    def _values_there(self, step: RelationStep, point: float) -> str:
        relations, written = relations_of(step.statement), relations_of(step.written)
        if len(relations) != 1 or len(relations[0].signs) != 1:
            return ""
        from utils.cas.symbolic_checks import SymbolicChecks

        shown: List[str] = []
        for part, text in zip(relations[0].parts, written[0].parts):
            function = SymbolicChecks.real_function(part, str(self.variable))
            value = function(point) if function is not None else None
            if value is None or not math.isfinite(value):
                return f" (where {text} is undefined)"
            if str(self.variable) in variables_in(part):
                shown.append(f"{text} = {value_text(six_digits(value))}")
        if solutions_of(step).constants or not shown:
            return ""
        return f" (there {' and '.join(shown)})"

    def _point(self, value: float) -> str:
        return str(point_text(value, self._notation))

    def _text(self, cells: Sequence[Cell], limit: int = 6) -> str:
        return str(set_text(pieces_of(cells), str(self.variable), self._notation, limit))

    def _first_solutions(self) -> Optional[str]:
        """Step 1's solutions as text, with the range they were looked for in."""
        first = self.steps[0].solutions
        if first is None:
            return None
        cells = Comparison(
            first, first, first, self._allowed, first.window, [v for v, _ in self._notation.constants]
        ).before
        text = self._text(cells)
        window = first.window
        if window is not None and self._reach.cut:
            return f"{text} (on {window.text()}; the pattern goes on)"
        if self._allowed is not None:
            text += " (under the given conditions)"
        return text

    def _notes(self) -> List[str]:
        notes: List[str] = []
        if (
            self._reach.cut
            and self._reach.window is not None
            and any(step.solutions is not None and step.solutions.window is not None for step in self.steps)
        ):
            notes.append(f"Trig equations were compared on {self._reach.window.text()}.")
        return notes


# ----- helpers ----------------------------------------------------------------------------


def _proportional(first: RelationStep, second: RelationStep, variable: str) -> bool:
    """Whether lhs - rhs of two single equations differ by a constant factor: moving terms and
    dividing by a number, which keep an empty set empty."""
    from utils.cas.equivalence import sample_points

    readings: List[SignReading] = []
    for step in (first, second):
        relations = relations_of(step.statement)
        if len(relations) != 1 or relations[0].signs != ("=",):
            return False
        readings.append(solutions_of(step).readings[0][0])
    ratios: List[float] = []
    for point in sample_points([variable]):
        values = [reading.difference(point[variable]) for reading in readings]
        one, other = values
        if one is None or other is None or not one or not other:
            continue
        if math.isfinite(one) and math.isfinite(other):
            ratios.append(other / one)
    return len(ratios) >= 8 and max(ratios) - min(ratios) <= 1e-8 * max(abs(ratio) for ratio in ratios)


def _undecided(step: RelationStep, reason: str) -> Dict[str, Any]:
    return {"step": step.number, "verdict": UNDECIDED, "method": NEITHER, "reason": reason}


def _result(
    records: List[Dict[str, Any]],
    verdict: str,
    first_wrong: Optional[int],
    solutions: Optional[str],
    ending: str,
    notes: List[str],
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "verdict": verdict,
        "first_wrong_step": first_wrong,
        "solutions": solutions,
        "steps": records,
        "summary": " ".join([_sentence(record) for record in records] + ([ending] if ending else [])),
    }
    if notes:
        result["notes"] = notes
    return result


def _sentence(record: Dict[str, Any]) -> str:
    number, verdict = record["step"], record["verdict"]
    if verdict == EQUIVALENT:
        note = f" ({record['note']})" if record.get("note") else ""
        return f"Step {number} follows from step {number - 1}{note}."
    if verdict == LOSES:
        return f"Step {number} loses solutions: {record['reason']}."
    if verdict == GAINS:
        return f"Step {number} gains solutions: {record['reason']}."
    if verdict == NOT_EQUIVALENT:
        return f"Step {number} does not follow from step {number - 1}: {record['reason']}."
    return f"Step {number} could not be checked against step {number - 1}: {record['reason']}."


def check_relations(texts: Sequence[str], statements: Sequence[Statement], given: Any) -> Dict[str, Any]:
    """check_steps for steps that are all equations or inequalities.

    Raises:
        ValueError: when the call is refused.
    """
    return RelationChecker(texts, statements, parse_given(given)).result()
