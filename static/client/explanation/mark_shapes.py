"""Marks as shapes in math coordinates, with their measured texts.

No browser imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Sequence, Tuple

from drawables.undefined import is_undefined
from explanation.explanation import MARK_COLORS, Mark, Step
from explanation.measured_text import angle_text, holds_back, length_text, value_text
from explanation.places import (
    Place,
    angle_degrees,
    distance,
    is_coordinates,
    is_right_angle,
    read_place,
)
from managers.object_names import objects_named

# Two places that are nearer than this share of their distance from the origin are one
_SAME_PLACE = 1e-9


@dataclass(frozen=True)
class MarkShape:
    """A mark ready to draw.

    Attributes:
        kind: As in ``Mark``
        color: A CSS color
        text: What is written at it, measured value included
        places: Where it stands; for a highlight those that get a ring
        objects: The objects a highlight outlines
        is_square: An angle mark drawn as a square corner
        measured: The value for the model, such as "angle A, C, B = 90°"; "" for a mark without one
    """

    kind: str
    color: str
    text: str
    places: Tuple[Place, ...] = ()
    objects: Tuple[Any, ...] = ()
    is_square: bool = False
    measured: str = ""

    def objects_marked(self) -> List[Any]:
        """The objects it is about, which stay bright with it: those outlined, and the points it stands on."""
        return [*self.objects, *(place.point for place in self.places if place.point is not None)]


def shapes_of(step: Step, drawables: Sequence[Any]) -> List[MarkShape]:
    """The step's marks on these objects; one that cannot be drawn on them is left out."""
    shapes = []
    for mark in step.marks:
        try:
            shapes.append(shape_of(mark, drawables))
        except ValueError:
            continue
    return shapes


def shape_of(mark: Mark, drawables: Sequence[Any]) -> MarkShape:
    """
    Raises:
        ValueError: A name or place is not on the drawing, or there is nothing to measure
    """
    color = MARK_COLORS[mark.color]
    if mark.kind == "highlight":
        return _highlight(mark, color, drawables)
    places = tuple(read_place(place, drawables) for place in mark.at)
    if mark.kind == "length":
        return _length(mark, color, places)
    if mark.kind == "angle":
        return _angle(mark, color, places)
    if mark.kind in ("arrow", "line") and len(places) == 2:
        _refuse_one_place(mark, places[0], places[1])
    return MarkShape(mark.kind, color, mark.text, places)


def _highlight(mark: Mark, color: str, drawables: Sequence[Any]) -> MarkShape:
    """Outlines of objects, and rings around places that are given by their coordinates."""
    places = tuple(read_place(text, drawables) for text in mark.at if is_coordinates(text))
    names = [text for text in mark.at if not is_coordinates(text)]
    return MarkShape(mark.kind, color, mark.text, places, _objects(names, drawables))


def _objects(names: Sequence[str], drawables: Sequence[Any]) -> Tuple[Any, ...]:
    found: List[Any] = []
    for name in names:
        named = [drawable for drawable in objects_named(drawables, name) if not is_undefined(drawable)]
        if not named:
            raise ValueError(f"'{name}' is not on the canvas")
        found += [drawable for drawable in named if not any(drawable is other for other in found)]
    return tuple(found)


def _length(mark: Mark, color: str, places: Tuple[Place, ...]) -> MarkShape:
    _refuse_one_place(mark, places[0], places[1])
    length = distance(places[0], places[1])
    measured = f"length {', '.join(mark.at)} {value_text(length)}"
    return MarkShape(mark.kind, color, length_text(mark.text, length, *places), places, measured=measured)


def _angle(mark: Mark, color: str, places: Tuple[Place, ...]) -> MarkShape:
    first, corner, last = places
    _refuse_one_place(mark, first, corner)
    _refuse_one_place(mark, corner, last)
    degrees = angle_degrees(first, corner, last)
    # A square corner would give the answer away while the text still asks for it
    is_square = is_right_angle(degrees) and not holds_back(mark.text)
    measured = f"angle {', '.join(mark.at)} {value_text(degrees)}°"
    text = angle_text(mark.text, degrees)
    return MarkShape(mark.kind, color, text, places, is_square=is_square, measured=measured)


def _refuse_one_place(mark: Mark, start: Place, end: Place) -> None:
    size = max(abs(start.x), abs(start.y), abs(end.x), abs(end.y))
    if distance(start, end) <= _SAME_PLACE * size:
        raise ValueError(f"two places of the mark ({', '.join(mark.at)}) are the same, so there is nothing to draw")
