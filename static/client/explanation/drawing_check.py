"""Whether an explanation fits the drawing it is about.

Every name and place is looked up before anything opens, so a step never points at nothing.

No browser imports.
"""

from __future__ import annotations

from typing import Any, List, Sequence

from drawables.undefined import is_undefined
from explanation.explanation import Explanation, Step
from explanation.mark_shapes import shape_of
from managers.object_names import objects_named

# So many names are listed when the model used one that is not there
_MOST_NAMES = 40


def problems_with(explanation: Explanation, drawables: Sequence[Any], unseen: Sequence[str] = ()) -> List[str]:
    """What in the steps is not on the drawing; empty when all of it can be shown.

    Args:
        explanation: What was read
        drawables: The objects on the canvas
        unseen: Names of sliders and datasets, which may stand among those to keep bright or to hide
    """
    problems: List[str] = []
    for number, step in enumerate(explanation.steps, 1):
        problems += _step_problems(step, f"step {number}", drawables, unseen)
    if any("is not on the canvas" in problem for problem in problems):
        problems.append(f"on the canvas are {_names_of(drawables)}")
    return problems


def measured_values(explanation: Explanation, drawables: Sequence[Any]) -> List[str]:
    """What the marks measure, for the model: "step 3: angle A, C, B = 90°"."""
    return [
        f"step {number}: {shape.measured}"
        for number, step in enumerate(explanation.steps, 1)
        for shape in (shape_of(mark, drawables) for mark in step.marks)
        if shape.measured
    ]


def _step_problems(step: Step, where: str, drawables: Sequence[Any], unseen: Sequence[str]) -> List[str]:
    problems = []
    for name in (*(step.focus or ()), *step.hide):
        if name not in unseen and not objects_named(drawables, name):
            problems.append(f"{where}: '{name}' is not on the canvas")
    hidden = [drawable for name in step.hide for drawable in objects_named(drawables, name)]
    for number, mark in enumerate(step.marks, 1):
        try:
            shape = shape_of(mark, drawables)
        except ValueError as error:
            problems.append(f"{where}, mark {number} ({mark.kind}): {error}")
            continue
        if shape.objects and not shape.places and all(_is_among(drawable, hidden) for drawable in shape.objects):
            problems.append(f"{where}, mark {number} (highlight): the step hides what it highlights")
    if step.focus is not None and not problems:
        lit = [drawable for name in step.focus for drawable in objects_named(drawables, name)]
        if all(is_undefined(drawable) or _is_among(drawable, hidden) for drawable in lit):
            problems.append(f"{where}: nothing in focus can be seen; name what stays bright, or give null for all")
    return problems


def _is_among(drawable: Any, others: Sequence[Any]) -> bool:
    return any(drawable is other for other in others)


def _names_of(drawables: Sequence[Any]) -> str:
    names = list(dict.fromkeys(drawable.name for drawable in drawables if drawable.name))
    listed = ", ".join(names[:_MOST_NAMES])
    return f"{listed} and {len(names) - _MOST_NAMES} more" if len(names) > _MOST_NAMES else listed
