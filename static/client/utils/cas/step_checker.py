"""The check_steps tool: does each step of a derivation follow from the one before?

Steps are all expressions, or all equations and inequalities. The latter are compared by
their real solutions (utils.cas.relation_checker). The rest of this module checks expressions:

Each step is an expression in standard syntax. Steps go through the input pipeline the
solve tool uses (InequalitySolver.prepared: Unicode notation, sin^2(x), ln, |x| bars, x(x+2)
and (x-1)(x+2) as products), so SymPy and math.js read the same text. Calculator spellings
are never rewritten. Then, for each pair of neighbouring steps:

1. A function written without parentheses (sin x, sin alone) makes the pair undecided, with
   the call to write (cas_text.misspellings).
2. A step neither engine can read makes the pair undecided, with the parse message.
3. A pair with a name the engines misread is undecided, with a hint: another function name
   used as a variable (gamma), a function glued to more than one letter (sinxy, sinxcosx),
   or xy against x and y.
4. A name that looks like a glued call or constant (sinx, xlnx, xe, xpi, cost) or starts
   with a function name (sqrt2, sinxe, costs) is read as one variable. If the steps are
   equivalent that way they are equivalent however it is read, with a note for a glued
   call; otherwise the pair is undecided with the form to write (sin(x), x*ln(x), x*e^x,
   sqrt(2)). Such a pair is never not_equivalent, and neither is one with a name of two
   letters or more that only one step has (exe, mx): it is undecided with a hint.
5. The numeric check (utils.cas.equivalence.compare, every variable varied) decides most
   pairs. "equivalent" is the answer, with a note when one step is undefined where the
   other is defined (log(x^2) and 2*log(x)), and SymPy is not asked.
   A pair that differs, but agrees with log read as the natural logarithm, is undecided.
6. Otherwise the server's SymPy engine is asked (operation "equivalent"), within a budget of
   SYMPY_BUDGET_S seconds for the whole derivation, and the two verdicts combine:

   | SymPy           | numeric                    | result                          |
   | equivalent      | undecided                  | equivalent                      |
   | equivalent      | not_equivalent             | undecided (the checks disagree) |
   | not_equivalent  | not_equivalent, undecided  | not_equivalent                  |
   | unknown or none | any                        | the numeric verdict             |

   A not_equivalent step's reason gives SymPy's difference when it has one
   ("step 2 - step 1 = -2*x (not 0)") and a readable point where the values differ.

The browser parts (math.js, SymPy requests) are imported when first used, so pytest
covers the module with Python stand-ins for them.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, cast

from expressions.expression_functions import with_natural_log
from utils.cas.cas_text import NAME_HINT, split_top_level_terms
from utils.cas.equivalence import (
    EQUIVALENT,
    NOT_EQUIVALENT,
    UNDECIDED,
    EquivalenceReport,
    Evaluator,
    Point,
    compare,
    distinct_value_texts,
    json_number,
    point_text,
)
from utils.cas.misread_names import (
    calculator_spellings,
    glued_names,
    lone_name,
    misread_pair,
    misspellings,
    variables_in,
    with_name_note,
)
from utils.cas.relation_checker import check_relations
from utils.cas.step_records import NATURAL_LOG_DOUBT
from utils.cas.step_relations import Statement, parse_step

MIN_STEPS = 2
MAX_STEPS = 12
MAX_STEP_LENGTH = 1000
# SymPy time for one derivation; the pairs after it are checked numerically only.
SYMPY_BUDGET_S = 12.0

# How each pair was decided
NUMERIC = "numeric"
SYMBOLIC = "symbolic"
BOTH = "symbolic+numeric"
NEITHER = "none"


class PreparedStep:
    """One step as the engines read it.

    Attributes:
        number: its position, from 1.
        text: the step as given.
        prepared: the text both engines read.
        variables: the names math.js reads as variables, sorted ([] when unreadable).
        evaluator: math.js's value at a point, or None when math.js cannot read the step.
        scale: the sum of |term| over the step's terms, when it is a sum of several.
        read_error: why math.js cannot read it ("" when it can).
        bare: why a function in it has no parentheses (sin x), "" when none has.
        glued: the names in it that look like a glued call or constant (sinx, xe), as
            cas_text.Misspellings.
    """

    __slots__ = ("number", "text", "prepared", "variables", "evaluator", "scale", "read_error", "bare", "glued")

    def __init__(self, number: int, text: str) -> None:
        self.number = number
        self.text = text
        self.prepared = text
        self.variables: List[str] = []
        self.evaluator: Optional[Evaluator] = None
        self.scale: Optional[Evaluator] = None
        self.read_error = ""
        self.bare = ""
        self.glued: List[Any] = []


class _Budget:
    """SymPy time left for this derivation."""

    def __init__(self, seconds: float) -> None:
        self.left = seconds
        self.ran_out_at: Optional[int] = None
        self.unavailable_at: Optional[int] = None


class StepChecker:
    """Every method is static."""

    @staticmethod
    def check_steps(steps: Any, given: Any = None) -> Any:
        """The verdict on each step of a derivation, as a dict, or "Error: ..." for bad input.

        given lists facts that hold for all the steps of an equation or inequality ("x > 0",
        "b = 6"). Its results also have "solutions" (step 1's) and the verdicts
        gains_solutions and loses_solutions (relation_checker).

        Returns {"verdict", "first_wrong_step", "steps": [{"step", "verdict", "method",
        "reason"?, "counterexample"?, "note"?}, ...], "summary"} with a record for each step
        from the second on; "notes" lists what limited the check (SymPy's budget).
        """
        try:
            texts = StepChecker._validated(steps)
            statements = StepChecker._statements(texts)
            if statements:
                return check_relations(texts, statements, given)
            if given:
                raise ValueError("given goes with equations and inequalities; leave it null for expressions.")
        except ValueError as error:
            return f"Error: {error}"
        prepared = [StepChecker._prepare(index + 1, text) for index, text in enumerate(texts)]
        budget = _Budget(SYMPY_BUDGET_S)
        records = [
            StepChecker._check_pair(prepared[index - 1], prepared[index], budget) for index in range(1, len(prepared))
        ]
        return StepChecker._result(records, budget)

    # ----- input --------------------------------------------------------------------------

    @staticmethod
    def _validated(steps: Any) -> List[str]:
        if isinstance(steps, str) or not isinstance(steps, (list, tuple)):
            raise ValueError("steps must be a list of expressions, equations or inequalities, one per step.")
        if len(steps) < MIN_STEPS:
            raise ValueError("a derivation needs at least 2 steps.")
        if len(steps) > MAX_STEPS:
            raise ValueError(f"check_steps takes at most {MAX_STEPS} steps; check a longer derivation in parts.")
        texts: List[str] = []
        for number, step in enumerate(steps, start=1):
            if not isinstance(step, str) or not step.strip():
                raise ValueError(f"step {number} must be a non-empty text.")
            if len(step) > MAX_STEP_LENGTH:
                raise ValueError(f"step {number} is longer than {MAX_STEP_LENGTH} characters.")
            texts.append(step.strip())
        return texts

    @staticmethod
    def _statements(texts: Sequence[str]) -> List[Statement]:
        """Each step as an equation or inequality, or [] when all are expressions."""
        statements: List[Statement] = []
        expression = 0
        for number, text in enumerate(texts, start=1):
            try:
                statement = parse_step(text)
            except ValueError as error:
                raise ValueError(f"step {number} ({text}): {error}.") from None
            if statement is None:
                expression = expression or number
            else:
                statements.append(statement)
        if statements and expression:
            raise ValueError(
                f"step {expression} ({texts[expression - 1]}) is an expression, but other steps are equations or "
                "inequalities; write every step as one, or every step as an expression. For a chain a = b = c of "
                "expressions, pass a, b and c."
            )
        return statements

    @staticmethod
    def _prepare(number: int, text: str) -> PreparedStep:
        step = PreparedStep(number, text)
        try:
            found = misspellings(text)
        except Exception:
            found = []
        step.bare = next((m.reason for m in found if m.bare), "")
        step.glued = [m for m in found if not m.bare]
        try:
            step.prepared = StepChecker._prepared_text(text)
            step.variables = variables_in(step.prepared)
        except Exception as error:
            step.read_error = _message(error)
            return step
        step.evaluator = StepChecker._evaluator(step.prepared)
        if step.evaluator is None:
            step.read_error = "math.js: it cannot be evaluated"
            return step
        terms = split_top_level_terms(step.prepared)
        if len(terms) > 1:
            step.scale = _sum_of_sizes([StepChecker._evaluator(term) for _, term in terms])
        return step

    @staticmethod
    def _prepared_text(text: str) -> str:
        """The text both engines read (InequalitySolver.prepared)."""
        from utils.cas.inequality_solver import InequalitySolver

        return str(InequalitySolver.prepared(text))

    @staticmethod
    def _evaluator(text: str) -> Optional[Evaluator]:
        from utils.cas.symbolic_checks import SymbolicChecks

        return cast(Optional[Evaluator], SymbolicChecks.scope_function(text))

    @staticmethod
    def _ask_sympy(first: str, second: str) -> Optional[Dict[str, Any]]:
        """The server's answer for second - first ({"result"}, {"error"}, {"timeout"}), None when unavailable."""
        from utils.cas.sympy_client import SympyClient

        return cast(Optional[Dict[str, Any]], SympyClient.compute("equivalent", first=first, second=second))

    # ----- one pair -----------------------------------------------------------------------

    @staticmethod
    def _check_pair(previous: PreparedStep, step: PreparedStep, budget: _Budget) -> Dict[str, Any]:
        record: Dict[str, Any] = {"step": step.number}
        misread = misread_pair(previous, step)
        if misread:
            return dict(record, verdict=UNDECIDED, method=NEITHER, reason=misread)
        glued = glued_names(previous, step)
        result = StepChecker._verdict(record, previous, step, budget, numeric_only=bool(glued))
        if result.get("verdict") == EQUIVALENT:
            return dict(with_name_note(result, [misspelling for misspelling in glued if misspelling.call]))
        if glued:
            # sinx read as a variable: a spelling never makes a step wrong
            return dict(record, verdict=UNDECIDED, method=NEITHER, reason=glued[0].reason)
        lone = lone_name(previous, step)
        if lone is not None and result.get("verdict") == NOT_EQUIVALENT:
            # a name only one step has may be a spelling the checks do not know (exe, mx)
            return dict(
                record, verdict=UNDECIDED, method=NEITHER, reason=f"{lone} is read as one variable; {NAME_HINT}"
            )
        if result.get("verdict") == NOT_EQUIVALENT and StepChecker._right_for_natural_log(previous, step):
            return dict(record, verdict=UNDECIDED, method=NUMERIC, reason=NATURAL_LOG_DOUBT)
        return result

    @staticmethod
    def _right_for_natural_log(previous: PreparedStep, step: PreparedStep) -> bool:
        """log(e^2) to 2: whether the pair agrees when log is read as ln."""
        texts = [with_natural_log(one.text) for one in (previous, step)]
        if texts == [previous.text, step.text]:
            return False
        first, second = (StepChecker._prepare(one.number, text) for one, text in zip((previous, step), texts))
        if first.evaluator is None or second.evaluator is None:
            return False
        report = StepChecker._compared(first, second, first.evaluator, second.evaluator)
        return bool(report.verdict == EQUIVALENT)

    @staticmethod
    def _compared(previous: PreparedStep, step: PreparedStep, first: Evaluator, second: Evaluator) -> EquivalenceReport:
        # a function name is never bound as a variable (it would hide the function)
        variables = sorted((set(previous.variables) | set(step.variables)) - calculator_spellings())
        return compare(first, second, variables, previous.scale, step.scale)

    @staticmethod
    def _verdict(
        record: Dict[str, Any], previous: PreparedStep, step: PreparedStep, budget: _Budget, numeric_only: bool
    ) -> Dict[str, Any]:
        """The record for a pair the engines read as written; numeric_only skips SymPy unless
        the numeric check cannot run."""
        numeric: Optional[EquivalenceReport] = None
        if previous.evaluator is not None and step.evaluator is not None:
            numeric = StepChecker._compared(previous, step, previous.evaluator, step.evaluator)
            if numeric.verdict == EQUIVALENT:
                return StepChecker._equivalent(record, previous, step, numeric, NUMERIC)
            if numeric_only:
                return dict(record, verdict=numeric.verdict)
        sympy = StepChecker._sympy_verdict(previous, step, budget)
        if numeric is None:
            return StepChecker._without_numeric(record, previous, step, sympy)
        return StepChecker._combined(record, previous, step, numeric, sympy)

    @staticmethod
    def _sympy_verdict(previous: PreparedStep, step: PreparedStep, budget: _Budget) -> Dict[str, Any]:
        """{"verdict": equivalent | not_equivalent | unknown | none, "difference", "error"?, "note"?}."""
        if budget.unavailable_at is not None:
            return {"verdict": "none"}
        if budget.left <= 0:
            if budget.ran_out_at is None:
                budget.ran_out_at = step.number
            return {"verdict": "none", "note": "budget"}
        started = time.time()
        response = StepChecker._ask_sympy(previous.prepared, step.prepared)
        budget.left -= time.time() - started
        if response is None:
            budget.unavailable_at = step.number
            return {"verdict": "none"}
        if response.get("error"):
            return {"verdict": "none", "error": str(response["error"])}
        if response.get("timeout"):
            return {"verdict": "unknown", "note": "timeout"}
        result = response.get("result")
        if not isinstance(result, dict) or result.get("verdict") not in (EQUIVALENT, NOT_EQUIVALENT, "unknown"):
            return {"verdict": "unknown"}
        return {"verdict": result["verdict"], "difference": result.get("difference")}

    @staticmethod
    def _without_numeric(
        record: Dict[str, Any], previous: PreparedStep, step: PreparedStep, sympy: Dict[str, Any]
    ) -> Dict[str, Any]:
        """A pair math.js cannot evaluate: SymPy's verdict, else undecided with the read error."""
        unreadable = previous if previous.evaluator is None else step
        if sympy["verdict"] == EQUIVALENT:
            return dict(record, verdict=EQUIVALENT, method=SYMBOLIC)
        if sympy["verdict"] == NOT_EQUIVALENT:
            return dict(
                record, verdict=NOT_EQUIVALENT, method=SYMBOLIC, reason=_difference_reason(previous, step, sympy)
            )
        reason = f"step {unreadable.number} cannot be read ({unreadable.read_error}"
        if sympy.get("error"):
            reason += f"; SymPy: {_trimmed(sympy['error'])}"
        return dict(record, verdict=UNDECIDED, method=NEITHER, reason=reason + ")")

    @staticmethod
    def _combined(
        record: Dict[str, Any],
        previous: PreparedStep,
        step: PreparedStep,
        numeric: EquivalenceReport,
        sympy: Dict[str, Any],
    ) -> Dict[str, Any]:
        """The verdict of a pair the numeric check did not call equivalent, with SymPy's."""
        symbolic = sympy["verdict"]
        if symbolic == EQUIVALENT:
            if numeric.verdict == NOT_EQUIVALENT:
                reason = "the checks disagree: SymPy finds the steps equivalent, but "
                return dict(
                    record, verdict=UNDECIDED, method=BOTH, reason=reason + _values_text(previous, step, numeric)
                )
            return StepChecker._equivalent(record, previous, step, numeric, SYMBOLIC)
        if symbolic == NOT_EQUIVALENT or numeric.verdict == NOT_EQUIVALENT:
            return StepChecker._not_equivalent(record, previous, step, numeric, sympy)
        return dict(
            record,
            verdict=UNDECIDED,
            method=NUMERIC if symbolic == "none" else BOTH,
            reason=_undecided_reason(previous, step, numeric, sympy),
        )

    @staticmethod
    def _not_equivalent(
        record: Dict[str, Any],
        previous: PreparedStep,
        step: PreparedStep,
        numeric: EquivalenceReport,
        sympy: Dict[str, Any],
    ) -> Dict[str, Any]:
        """A step one check proved wrong (and the other did not prove right): SymPy's difference,
        when it has one, and the numeric counterexample."""
        numeric_wrong = numeric.verdict == NOT_EQUIVALENT
        symbolic_wrong = sympy["verdict"] == NOT_EQUIVALENT
        parts = []
        if symbolic_wrong or sympy.get("difference"):
            parts.append(_difference_reason(previous, step, sympy))
        if numeric_wrong:
            parts.append(_values_text(previous, step, numeric))
        if numeric_wrong and (symbolic_wrong or sympy.get("difference")):
            method = BOTH
        else:
            method = NUMERIC if numeric_wrong else SYMBOLIC
        result = dict(record, verdict=NOT_EQUIVALENT, method=method, reason="; ".join(parts))
        if numeric_wrong and numeric.counterexample is not None:
            result["counterexample"] = _counterexample(numeric)
        return result

    @staticmethod
    def _equivalent(
        record: Dict[str, Any], previous: PreparedStep, step: PreparedStep, numeric: EquivalenceReport, method: str
    ) -> Dict[str, Any]:
        result = dict(record, verdict=EQUIVALENT, method=method)
        if numeric.undefined_point is not None:
            undefined = previous if numeric.undefined_side == 1 else step
            where = f" at {point_text(numeric.undefined_point)}" if numeric.undefined_point else ""
            result["note"] = f"equivalent where both are defined; step {undefined.number} is undefined{where}"
        return result

    # ----- the result ---------------------------------------------------------------------

    @staticmethod
    def _result(records: List[Dict[str, Any]], budget: _Budget) -> Dict[str, Any]:
        verdicts = [record["verdict"] for record in records]
        wrong = [record["step"] for record in records if record["verdict"] == NOT_EQUIVALENT]
        if wrong:
            verdict = NOT_EQUIVALENT
        elif UNDECIDED in verdicts:
            verdict = UNDECIDED
        else:
            verdict = EQUIVALENT
        result: Dict[str, Any] = {
            "verdict": verdict,
            "first_wrong_step": wrong[0] if wrong else None,
            "steps": records,
            "summary": " ".join(_sentence(record) for record in records),
        }
        notes = []
        if budget.ran_out_at is not None:
            notes.append(
                f"SymPy's time budget ({SYMPY_BUDGET_S:g} s) ran out: from step {budget.ran_out_at} on, "
                "the steps were checked numerically only."
            )
        if budget.unavailable_at is not None:
            notes.append(
                f"SymPy was not available: from step {budget.unavailable_at} on, the steps were checked numerically only."
            )
        if notes:
            result["notes"] = notes
        return result


def _sentence(record: Dict[str, Any]) -> str:
    number = record["step"]
    if record["verdict"] == EQUIVALENT:
        note = record.get("note")
        if note:
            return f"Step {number} follows from step {number - 1} ({note})."
        return f"Step {number} follows from step {number - 1}."
    if record["verdict"] == NOT_EQUIVALENT:
        return f"Step {number} is not equivalent to step {number - 1}: {record['reason']}."
    return f"Step {number} could not be checked against step {number - 1}: {record['reason']}."


def _undecided_reason(
    previous: PreparedStep, step: PreparedStep, numeric: EquivalenceReport, sympy: Dict[str, Any]
) -> str:
    reason = f"the numeric check could not decide ({_step_words(numeric.reason, previous, step)})"
    if sympy.get("note") == "timeout":
        return reason + " and SymPy ran out of time"
    if sympy.get("error"):
        return reason + f" and SymPy could not read a step ({_trimmed(sympy['error'])})"
    if sympy["verdict"] == "unknown":
        reason += " and SymPy could not show that the difference is 0"
        if sympy.get("difference"):
            reason += f" (step {step.number} - step {previous.number} = {sympy['difference']})"
    return reason


def _step_words(reason: str, previous: PreparedStep, step: PreparedStep) -> str:
    """The numeric check's reason with the steps named: "step 1 has no real value ..."."""
    for words, replacement in (
        ("the first expression", f"step {previous.number}"),
        ("the second expression", f"step {step.number}"),
        ("neither expression", "neither step"),
        ("the expressions", "the steps"),
    ):
        reason = reason.replace(words, replacement)
    return reason


def _difference_reason(previous: PreparedStep, step: PreparedStep, sympy: Dict[str, Any]) -> str:
    difference = sympy.get("difference")
    if not difference:
        return f"SymPy finds step {step.number} - step {previous.number} is not 0"
    return f"step {step.number} - step {previous.number} = {difference} (not 0)"


def _values_text(previous: PreparedStep, step: PreparedStep, numeric: EquivalenceReport) -> str:
    """ "at x = 1, step 1 = 3 and step 2 = 1" (without "at" when there are no variables)."""
    first, second = numeric.first_value, numeric.second_value
    if first is None or second is None:
        return "their values differ"
    texts = distinct_value_texts(first, second)
    values = f"step {previous.number} = {texts[0]} and step {step.number} = {texts[1]}"
    return f"at {point_text(numeric.counterexample)}, {values}" if numeric.counterexample else values


def _counterexample(numeric: EquivalenceReport) -> Dict[str, Any]:
    point: Point = numeric.counterexample or {}
    return {
        "at": {name: json_number(value) for name, value in point.items()},
        "previous": json_number(numeric.first_value) if numeric.first_value is not None else None,
        "this": json_number(numeric.second_value) if numeric.second_value is not None else None,
    }


def _sum_of_sizes(terms: Sequence[Optional[Evaluator]]) -> Optional[Evaluator]:
    """sum |term(point)| as an evaluator, or None when a term cannot be evaluated."""
    if any(term is None for term in terms):
        return None
    functions = [term for term in terms if term is not None]

    def scale(point: Point) -> Optional[float]:
        total = 0.0
        for function in functions:
            value = function(point)
            if value is None:
                return None
            total += abs(value)
        return total

    return scale


def _message(error: Exception) -> str:
    return _trimmed(str(getattr(error, "message", "") or error)) or type(error).__name__


def _trimmed(text: str) -> str:
    return str(text).strip().rstrip(".")
