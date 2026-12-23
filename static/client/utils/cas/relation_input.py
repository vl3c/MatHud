"""The input of check_steps for equations and inequalities, read: its steps and given facts.

A step is prepared the way the solve tool prepares its input, and the values passed in given
are put in for their names. What cannot be read rightly is refused with the form to write
(Refused, for the whole call), or noted on the step, which is then undecided.
"""

from __future__ import annotations

import re
from typing import Any, List, NamedTuple, Optional, Set, Tuple

from utils.cas.misread_names import misspellings, variables_in
from utils.cas.solution_sets import StepSet
from utils.cas.step_relations import (
    Group,
    Relation,
    Statement,
    isolated,
    parse_step,
    relations_of,
    with_parts,
)

MAX_GIVEN = 8

_INDEXED_NAME = re.compile(r"^([A-Za-z])_?\d+$")
# Names math.js reads as constants, which a physics formula uses as letters
_CONSTANT_NAMES = {
    "E": "E is read as the number e = 2.718...; use another letter (W, or E_0)",
    "i": "i is the imaginary unit, and only real solutions are compared; write 'no real solution', or rename the letter",
}


class Refused(ValueError):
    """The whole call is refused; the message says what to write."""


class RelationStep:
    """One step.

    Attributes:
        number: its position, from 1.
        text: as given.
        written: the statement as given.
        statement: with the given values put in and the expressions prepared for math.js.
        variables: the names in it, sorted.
        glued, bare: its misspelled names, as misread_names.ReadStep has them.
        solutions: its solution set, None when it cannot be found; problem then says why.
    """

    def __init__(self, number: int, text: str, written: Statement) -> None:
        self.number = number
        self.text = text
        self.written = written
        self.statement = written
        self.variables: List[str] = []
        self.glued: List[Any] = []
        self.bare = ""
        self.solutions: Optional[StepSet] = None
        self.problem = ""


class Given(NamedTuple):
    """What holds for the whole derivation: values to put in for names, and conditions."""

    values: List[Tuple[str, str]]
    conditions: List[Statement]

    def put_into(self, text: str) -> str:
        """text with the given values put in for their names."""
        from expressions.compiled_expression import substitute_variable

        for name, value in self.values:
            text = str(substitute_variable(text, name, f"({value})"))
        return text


def parse_given(given: Any) -> Given:
    """The given argument: "b = 6" and "u = x^2" are values, "x > 0" a condition.

    Raises:
        ValueError: when an entry is neither.
    """
    if given is None or given == "":
        return Given([], [])
    if isinstance(given, str) or not isinstance(given, (list, tuple)):
        raise ValueError("given must be a list of facts, such as ['x > 0', 'b = 6'].")
    if len(given) > MAX_GIVEN:
        raise ValueError(f"given takes at most {MAX_GIVEN} facts.")
    values: List[Tuple[str, str]] = []
    conditions: List[Statement] = []
    for entry in given:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError("each fact in given must be text, such as 'x > 0' or 'b = 6'.")
        try:
            statement = parse_step(entry)
        except ValueError as error:
            raise ValueError(f"given {entry.strip()!r}: {error}.") from None
        if statement is None:
            raise ValueError(f"given {entry.strip()!r} is no fact; write a condition (x > 0) or a value (b = 6).")
        statement = with_parts(statement, prepared_text)
        _refuse_constant_names(statement, f"given {entry.strip()!r}")
        value = isolated(statement, variables_in) if isinstance(statement, Relation) else None
        if value is not None and value[1] == "=":
            values.append((value[0], value[2]))
        else:
            conditions.append(statement)
    return Given(values, conditions)


def solutions_of(step: RelationStep) -> StepSet:
    if step.solutions is None:
        raise ValueError(f"step {step.number} has no solution set")
    return step.solutions


def prepared_text(text: str) -> str:
    from utils.cas.inequality_solver import InequalitySolver

    return str(InequalitySolver.prepared(text))


def names_of(statement: Statement) -> List[str]:
    names: Set[str] = set()
    for relation in relations_of(statement):
        for part in relation.parts:
            names |= set(variables_in(part))
    return sorted(names)


def _refuse_constant_names(statement: Statement, where: str) -> None:
    from utils.cas.inequality_solver import _names

    for relation in relations_of(statement):
        for part in relation.parts:
            for name in _names(part):
                if name in _CONSTANT_NAMES:
                    raise Refused(f"{where}: {_CONSTANT_NAMES[name]}.")


def _refuse_indexed_roots(step: RelationStep) -> None:
    """x_1 = 2 or x_2 = 3 names two unknowns."""
    if not isinstance(step.statement, Group):
        return
    alone = [isolated(relation, variables_in) for relation in relations_of(step.statement)]
    names = {one[0] for one in alone if one is not None}
    letters = {match.group(1) for match in (_INDEXED_NAME.match(name) for name in names) if match is not None}
    if len(names) > 1 and len(letters) == 1 and all(_INDEXED_NAME.match(name) for name in names):
        letter = letters.pop()
        raise Refused(f"step {step.number} names each root; write {letter} = ... or {letter} = ... instead.")


def _refuse_roots_joined_by_and(step: RelationStep) -> None:
    """x = 2 and x = 3 is meant as x = 2 or x = 3."""
    if not isinstance(step.statement, Group) or step.statement.word != "and":
        return
    alone = [isolated(part, variables_in) for part in step.statement.parts if isinstance(part, Relation)]
    names = [one[0] for one in alone if one is not None and one[1] == "="]
    for name in names:
        if names.count(name) > 1:
            raise Refused(
                f"step {step.number} gives {name} two values at once; write alternatives with 'or' "
                f"({name} = 2 or {name} = 3)."
            )


def prepare(step: RelationStep, given: Given) -> None:
    """Reads the step: its misspelled names, its text for math.js and its variables."""
    for relation in relations_of(step.written):
        for part in relation.parts:
            found = misspellings(part)
            step.bare = step.bare or next((one.reason for one in found if one.bare), "")
            step.glued += [one for one in found if not one.bare]
    try:
        step.statement = with_parts(step.written, prepared_text)
        _refuse_constant_names(step.statement, f"step {step.number}")
        _refuse_indexed_roots(step)
        _refuse_roots_joined_by_and(step)
        step.statement = with_parts(step.statement, given.put_into)
        step.variables = names_of(step.statement)
    except Refused:
        raise
    except Exception as error:
        step.problem = str(getattr(error, "message", "") or error).strip().rstrip(".") or "it cannot be read"
