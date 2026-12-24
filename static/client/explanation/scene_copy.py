"""The copy of the drawing that an explanation shows, and which part of it a step lights up.

The stage draws copies, not the objects themselves: a curve keeps its last plot on itself, so a
second view of the same curve would replace the plot of the canvas. A copy also stays as it was when
the explanation opened, slider values included.

No browser imports.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Set, Tuple

from drawables.parameter import format_value
from explanation.explanation import Step
from managers.drawable_dependency_manager import parts_of
from managers.object_names import objects_named
from managers.plot_kinds import parts_of_plot, plot_kind
from view.content_extent import POLYGON_CLASSES

if TYPE_CHECKING:
    from managers.drawable_manager import DrawableManager

GRAPH_CLASSES = ("Graph", "DirectedGraph", "UndirectedGraph", "Tree")
# Kept with the drawing, but nothing to see
_NEVER_DRAWN = ("Construction", "Dataset", "Parameter")


@dataclass(frozen=True)
class SplitScene:
    """A step's objects in drawing order, each with whether it is bright.

    Attributes:
        objects: The objects to draw, and whether each belongs on the bright layer
        has_focus: Whether the rest of the drawing fades
        named: The objects the step is about, in focus or marked, without what they are drawn through
    """

    objects: Tuple[Tuple[Any, bool], ...]
    has_focus: bool
    named: Tuple[Any, ...]


def drawn_objects(managers: "DrawableManager") -> List[Any]:
    """Everything on the canvas that an explanation can name."""
    return [drawable for drawable in managers.drawables.get_all() if drawable.get_class_name() not in _NEVER_DRAWN]


class SceneCopy:
    """Copies of everything on the canvas.

    Attributes:
        drawables: The copies, also of objects that are drawn through their parts, such as polygons
        slider_texts: The sliders' names and values as the slider panel shows them
    """

    def __init__(self, managers: "DrawableManager") -> None:
        originals = drawn_objects(managers)
        self.drawables: List[Any] = deepcopy(originals, {})
        copies = {id(original): copy for original, copy in zip(originals, self.drawables)}
        in_order = managers.drawables.get_renderables_with_layering()
        self._drawn: List[Any] = [copies[id(original)] for original in in_order if id(original) in copies]
        sliders: List[Any] = list(managers.drawables.Parameters)
        self._slider_values: Dict[str, float] = {slider.name: float(slider.value) for slider in sliders}
        self.slider_texts: Tuple[Tuple[str, str], ...] = tuple(
            (slider.name, format_value(slider.value, slider.step)) for slider in sliders
        )

    def slider_values(self) -> Dict[str, float]:
        return dict(self._slider_values)

    def named(self, names: Iterable[str]) -> List[Any]:
        """The objects with these names; a segment and a vector can share one, and then both count."""
        found = {id(drawable): drawable for name in names for drawable in objects_named(self.drawables, name)}
        return list(found.values())

    def split(self, step: Step, marked: Iterable[Any] = ()) -> SplitScene:
        """What a step shows, and what of it is bright: its focus, and the objects its marks are about."""
        named = [*self.named(step.focus or ()), *marked]
        bright = {id(drawable) for drawable in self._with_parts(named)}
        hidden = self._hidden_with(self.named(step.hide), bright)
        has_focus = step.focus is not None
        return SplitScene(
            tuple(
                (drawable, not has_focus or id(drawable) in bright)
                for drawable in self._drawn
                if id(drawable) not in hidden
            ),
            has_focus,
            tuple(drawable for drawable in named if id(drawable) not in hidden),
        )

    def outline_of(self, drawable: Any) -> List[Any]:
        """What to draw for the outline of an object: itself, or the sides, edges or bars it is made of."""
        is_plot = plot_kind(drawable.get_class_name()) is not None  # one with parts draws nothing itself
        if any(drawable is other for other in self._drawn) and not (is_plot and self.parts_of(drawable)):
            return [drawable]
        parts = [part for part in self._with_parts([drawable]) if any(part is other for other in self._drawn)]
        return [part for part in parts if part.get_class_name() != "Point"] or parts

    def parts_of(self, drawable: Any) -> List[Any]:
        """What an object is drawn through, one level down: sides, ends, a center, the bars of a plot."""
        if plot_kind(drawable.get_class_name()) is not None:
            return list(parts_of_plot(drawable, self.drawables))
        return list(parts_of(drawable))

    def _with_parts(self, drawables: Iterable[Any]) -> List[Any]:
        """The objects and everything they are drawn through."""
        found: Dict[int, Any] = {}
        waiting = list(drawables)
        while waiting:
            drawable = waiting.pop()
            if id(drawable) not in found:
                found[id(drawable)] = drawable
                waiting.extend(self.parts_of(drawable))
        return list(found.values())

    def _hidden_with(self, named: List[Any], bright: Set[int]) -> Set[int]:
        """The ids of the named objects, and of what a figure or plot among them is made of.

        What something still shown is drawn through stays, and so does what is in focus.
        """
        hidden = {id(drawable) for drawable in named}
        made_of = {id(part): part for owner in named if _is_made_of_parts(owner) for part in self._with_parts([owner])}
        parts = made_of.keys() - hidden - bright
        angles = [
            drawable
            for drawable in self.drawables
            if drawable.get_class_name() == "Angle"
            and id(drawable) not in bright
            and id(drawable.segment1) in made_of
            and id(drawable.segment2) in made_of
        ]
        # The angles of the figure go too, except between two sides that stay
        without_angles = hidden | (parts - self._needed_by_others(hidden | parts | {id(angle) for angle in angles}))
        for angle in angles:
            if id(angle.segment1) in without_angles or id(angle.segment2) in without_angles:
                hidden.add(id(angle))
        return hidden | (parts - self._needed_by_others(hidden | parts))

    def _needed_by_others(self, left_out: Set[int]) -> Set[int]:
        """The ids of all that the other objects are drawn through."""
        others = [drawable for drawable in self.drawables if id(drawable) not in left_out]
        return {id(part) for part in self._with_parts(others)}


def _is_made_of_parts(drawable: Any) -> bool:
    """Whether an object is only its parts: without them, nothing of it is left to see.

    A shaded area, an angle or a segment is drawn by itself, and stands on objects that count on their own.
    """
    class_name = drawable.get_class_name()
    return class_name in POLYGON_CLASSES or class_name in GRAPH_CLASSES or plot_kind(class_name) is not None
