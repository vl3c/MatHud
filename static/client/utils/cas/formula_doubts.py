"""Steps with several letters that differ and may still be no mistake (check_steps).

Each function gives the reason a step cannot be judged, which says what to write or to pass in
given, or "".
"""

from __future__ import annotations

import re
from typing import List, Sequence, Set

from utils.cas.misread_names import variables_in
from utils.cas.relation_input import RelationStep
from utils.cas.step_relations import relations_of

# A side that is one call: f(x), P(10), h(-2)
_CALL_SIDE = re.compile(r"^([A-Za-z])\(\s*-?\s*(?:[A-Za-z]|[0-9.]+)\s*\)$")
_TRIG = re.compile(r"(?:sin|cos|tan|cot|sec|csc)\s*\(")
_TRIG_ANGLE = re.compile(r"(?:^|[^a-z])(?:sin|cos|tan)\(([^()]*)\)")
_INVERSE_RANGES = (
    ("asin", "-pi/2 <= angle <= pi/2"),
    ("arcsin", "-pi/2 <= angle <= pi/2"),
    ("acos", "0 <= angle <= pi"),
    ("arccos", "0 <= angle <= pi"),
    ("atan", "-pi/2 < angle < pi/2"),
    ("arctan", "-pi/2 < angle < pi/2"),
)
_DEGREES = re.compile(r"(?:^|[^0-9.])(?:30|45|60|90|180|270|360)(?![0-9.°])")


def written_parts(step: RelationStep) -> List[str]:
    return [part for relation in relations_of(step.written) for part in relation.parts]


def listed(names: Sequence[str]) -> str:
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else list(names))


class FunctionCalls:
    """Letters written as functions, f(x) = x^2, which the checker reads as products.

    The product reading is right as long as every step has the same call: f*x stands for the
    value. f(2) or f(-x) beside f(x) is another value, not the product.
    """

    def __init__(self, steps: Sequence[RelationStep]) -> None:
        parts = [part.strip() for step in steps for part in written_parts(step)]
        names = {name for step in steps for name in step.variables}
        found = [match for match in map(_CALL_SIDE.match, parts) if match is not None]
        self._names = sorted({match.group(1) for match in found} & names)
        calls: Set[str] = set()
        for name in self._names:
            pattern = re.compile(r"(?:^|[^A-Za-z_])" + name + r"\(([^()]*)\)")
            calls |= {name + call.replace(" ", "") for part in parts for call in pattern.findall(part)}
        self.several = len(calls) > 1
        name = self._names[0] if self._names else ""
        self.reason = (
            f"{name}(...) is read as the product of {name} and what is in the parentheses; write y for the value of the "
            f"function (y = ...), and pass the number put in for its letter in given"
            if self._names
            else ""
        )


def swapped_letters(previous: RelationStep, step: RelationStep) -> str:
    """x = 2y + 3 after y = 2x + 3: the first step of finding an inverse function."""
    if not {"x", "y"} <= set(previous.variables) & set(step.variables):
        return ""
    before = [_without_spaces(part) for part in written_parts(previous)]
    after = [_without_spaces(part) for part in written_parts(step)]
    swapped = [_swap(part) for part in before]
    if before != after and (swapped == after or swapped[::-1] == after):
        return (
            "x and y are swapped, which gives the inverse function and not the same equation; to check how the inverse "
            f"was solved, start at step {step.number}"
        )
    return ""


def _without_spaces(text: str) -> str:
    return text.replace(" ", "")


def _swap(text: str) -> str:
    return "".join({"x": "y", "y": "x"}.get(letter, letter) for letter in text)


def degrees_meant(steps: Sequence[RelationStep]) -> str:
    """A + B = 90 beside sin(A): 90 is a number of radians to the checker."""
    parts = [part for step in steps for part in written_parts(step)]
    if any(_TRIG.search(part) for part in parts) and any(_DEGREES.search(part) for part in parts):
        return "angles are in radians; if degrees are meant, write 90° or pi/2 for 90"
    return ""


def glued_product(previous: RelationStep, step: RelationStep) -> str:
    """nRT beside T is a product, unless the other step has nRT or this one T too (x = xi + v*t)."""
    for one, other in ((previous, step), (step, previous)):
        for name in one.variables:
            letters = [letter for letter in other.variables if len(letter) == 1 and letter not in one.variables]
            if 2 <= len(name) <= 4 and name.isalpha() and name not in other.variables:
                if any(letter in name for letter in letters):
                    return f"{name} is read as one variable; if it is a product, write {'*'.join(name)}"
    return ""


def letters_changed(steps: Sequence[RelationStep], number: int) -> str:
    """Why step number may be no mistake though it differs: it has a letter of its own, or lacks
    one of the step before, for which a value was put in."""
    previous, step = steps[number - 2], steps[number - 1]
    new = brought_in(steps, number)
    if new:
        return (
            f"{listed(new)} is not in the steps before; if it stands for something, pass that in given, "
            f"such as '{new[0]} = ...'"
        )
    gone = sorted(set(previous.variables) - set(step.variables))
    if gone:
        values = ", ".join(f"'{name} = ...'" for name in gone[:3])
        return (
            f"it has no {listed(gone)} any more and does not follow for all values of {listed(gone)}; "
            f"if a value was put in, pass it in given, such as [{values}]"
        )
    return ""


def brought_in(steps: Sequence[RelationStep], number: int) -> List[str]:
    """The letters of step number that no step before has."""
    return sorted(set(steps[number - 1].variables) - {name for one in steps[: number - 1] for name in one.variables})


def angle_range(steps: Sequence[RelationStep], target: str) -> str:
    """The range to pass for the angle that an inverse function gives: '-pi/2 <= w*t <= pi/2'."""
    parts = [part for step in steps for part in written_parts(step)]
    angles = [angle.strip() for part in parts for angle in _TRIG_ANGLE.findall(part)]
    angle = next((one for one in angles if target in variables_in(one)), "")
    for inverse, limits in _INVERSE_RANGES:
        if angle and any(inverse in part for part in parts):
            return limits.replace("angle", angle)
    return ""
