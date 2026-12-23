"""Why a pair of steps is undecided rather than wrong: a spelling or a convention (check_steps).

A step that differs from the one before may still be right as it was meant: log for the
logarithm to base 10, degrees for radians, one solution of a trig equation in the interval
the problem had in mind, or a cube root of a negative number. ConventionDoubts looks for
these after a difference is found and says what to write to settle it.
"""

from __future__ import annotations

import math
import re
from typing import Callable, Optional

from utils.cas.misread_names import glued_doubts
from utils.cas.relation_input import Given, RelationStep, prepared_text, solutions_of
from utils.cas.relation_readings import Clock, Unreadable
from utils.cas.rounded_steps import rounding_between
from utils.cas.solution_sets import (
    Comparison,
    Notation,
    Reach,
    StepSet,
    pieces_of,
    point_text,
    set_text,
    witness,
)
from utils.cas.step_relations import Statement, relations_of, with_parts

_NATURAL_LOG = re.compile(r"(?<![A-Za-z_0-9])log\s*\(([^(),]|\([^(),]*\))*\)")
# sin(30), tan(35.5): a plain number as the angle
_ANGLE_NUMBER = re.compile(r"(?<![A-Za-z_0-9])((?:sin|cos|tan|sec|csc|cot)\s*\(\s*(\d+(?:\.\d+)?))\s*\)")
_BASE_TEN = "log is the natural logarithm here, and the step is right for base 10; write log10(...)"
_FRACTION_POWER = re.compile(r"\^\s*\(\s*-?\d+\s*/\s*\d*[13579]\s*\)")


class ConventionDoubts:
    """The doubts about one derivation.

    Args:
        variable: its unknown.
        given: the facts passed in given, and allowed the numbers its conditions allow.
        reach: where trig equations are compared.
        clock: the time left.
        notation: how numbers are written.
    """

    def __init__(
        self, variable: str, given: Given, allowed: Optional[StepSet], reach: Reach, clock: Clock, notation: Notation
    ) -> None:
        self._variable = variable
        self._given = given
        self._allowed = allowed
        self._reach = reach
        self._clock = clock
        self._notation = notation

    def explain(self, previous: RelationStep, step: RelationStep, found: Comparison) -> str:
        """Why the pair is undecided rather than wrong: a spelling or a convention that would
        explain the difference; "" when there is none."""
        known = {name for name, _ in self._given.values}  # a name with a value is a variable
        glued = [one for one in glued_doubts(previous, step) if one.name not in known]
        if glued:
            return str(glued[0].reason)
        for one in (previous, step):
            division = _ambiguous_division(one)
            if division:
                return f"step {one.number}: {division}"
        return (
            self._one_turn_doubt(previous, step, found)
            or self._degree_doubt(previous, step, found)
            or self._base_ten_doubt(previous, step)
            or self._constant_degrees_doubt(previous, step)
            or self._root_doubt(previous, step, found)
        )

    def _one_turn_doubt(self, previous: RelationStep, step: RelationStep, found: Comparison) -> str:
        """sin(x) = 1/2 to x = pi/6: right for an acute angle, one of two in a turn."""
        before, after = solutions_of(previous), solutions_of(step)
        if not self._reach.cut or before.window is None or after.window is not None or found.new:
            return ""
        name = self._variable
        turn = point_text(_period(self._reach))
        acute = f", or ['0 < {name} < pi/2'] for an acute angle" if turn == "2*pi" else ""
        others = set_text(pieces_of(found.lost), name, self._notation, 2)
        return (
            f"step {previous.number} repeats without end and also has {others}; pass the interval that is meant in "
            f"given, such as ['0 <= {name} <= {turn}']{acute}"
        )

    def _degree_doubt(self, previous: RelationStep, step: RelationStep, found: Comparison) -> str:
        before, after = solutions_of(previous), solutions_of(step)
        if before.window is None or not found.new:
            return ""
        for value, text in after.constants:
            low, high = ((value + side * 0.5) * math.pi / 180 for side in (-1, 1))
            if any(low <= point <= high for point in before.breakpoints if point != 0) and re.match(r"^[\d.]+$", text):
                return f"{text} is read in radians, and would fit in degrees; write {text}°"
        return ""

    def _base_ten_doubt(self, previous: RelationStep, step: RelationStep) -> str:
        """log(x) = 2 to x = 100 is right for the logarithm to base 10; so is
        log(x) + log(x-3) = 1 to x(x-3) = 10, though that adds a solution."""
        return _BASE_TEN if self._right_when_read(previous, step, _with_base_ten, may_gain=True) else ""

    def reference_after(self, doubt: str, step: RelationStep) -> Optional[StepSet]:
        """What the steps after a doubt are compared with: the solutions of step, where the
        derivation starts, for the logarithm to base 10 when that is the doubt; else None."""
        return self._read(with_parts(step.written, _with_base_ten)) if doubt == _BASE_TEN else None

    def _constant_degrees_doubt(self, previous: RelationStep, step: RelationStep) -> str:
        """h = 50*tan(35) to h = 35.01 is right in degrees."""
        if not self._right_when_read(previous, step, _with_degrees):
            return ""
        texts = [part for one in (previous, step) for relation in relations_of(one.written) for part in relation.parts]
        angle = next(match.group(2) for match in map(_ANGLE_NUMBER.search, texts) if match is not None)
        return f"{angle} is read in radians, and the step is right in degrees; write {angle}°"

    def _read(self, written: Statement) -> Optional[StepSet]:
        try:
            statement = with_parts(with_parts(written, prepared_text), self._given.put_into)
            return StepSet(statement, self._variable, self._reach, self._clock)
        except Unreadable:
            return None

    def _right_when_read(
        self, previous: RelationStep, step: RelationStep, change: Callable[[str], str], may_gain: bool = False
    ) -> bool:
        """Whether change alters the steps as written, and the pair is right as altered (apart
        from single added solutions with may_gain)."""
        pair = [with_parts(one.written, change) for one in (previous, step)]
        if pair == [previous.written, step.written]:
            return False
        before, after = self._read(pair[0]), self._read(pair[1])
        if before is None or after is None:
            return False
        found = Comparison(before, after, before, self._allowed, before.window or after.window)
        if not found.lost_from_reference and (not found.new or may_gain and all(one.is_point for one in found.new)):
            return True
        exact, written = pieces_of(found.before), pieces_of(found.after)
        return rounding_between(exact, written, [before.statement], after.statement, self._variable) is not None

    def _root_doubt(self, previous: RelationStep, step: RelationStep, found: Comparison) -> str:
        """x^(2/3) = 4 to x = ±8: a fractional power of a negative number has no real value here."""
        cells = found.lost_from_reference + found.new
        for one in (previous, step):
            if not any(
                _FRACTION_POWER.search(part) for relation in relations_of(one.written) for part in relation.parts
            ):
                continue
            readings = [reading for row in solutions_of(one).readings for reading in row]
            if any(reading.difference(witness(cell)) is None for cell in cells for reading in readings):
                return (
                    "a fractional power of a negative number has no real value here; "
                    "write cbrt(x) for the real cube root (cbrt(x)^2 for x^(2/3))"
                )
        return ""


def _ambiguous_division(step: RelationStep) -> str:
    from utils.cas.inequality_solver import InequalitySolver

    for relation in relations_of(step.written):
        for part in relation.parts:
            try:
                InequalitySolver.refuse_ambiguous_division(part)
            except ValueError as error:
                return str(error).rstrip(".")
    return ""


def _with_base_ten(text: str) -> str:
    return _NATURAL_LOG.sub(lambda match: "log10" + match.group(0)[3:], text)


def _with_degrees(text: str) -> str:
    return _ANGLE_NUMBER.sub(lambda match: match.group(1) + "°)", text)


def _period(reach: Reach) -> float:
    if reach.window is None:
        return 2 * math.pi
    return float(max(abs(reach.window.lower), abs(reach.window.upper)))
