"""A figure that is asked where its point is at one value after another, and the answers.

No browser imports.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Protocol, Sequence

from utils.geometry.path_shapes import Vec, extent

# How far a drawn stretch may be from the bent path, for the size of the path or, if that is smaller,
# of what the screen shows
FLATNESS = 6e-4
# A turn of more than this (in radians) may be a corner, which a step can cut off far more than a bend
SHARP_TURN = 0.5
# Places farther away than this many times the size, and than this many views, are on their way to infinity
_FAR = 20.0
_FAR_OUT_OF_VIEW = 3.0
# A place this many times the size away is infinity, met but for rounding
_INFINITE = 1e9
_NO_SIZE = 1e-9


class MovingFigure(Protocol):
    """What ``sample_path`` asks: a copy of a figure in which one thing moves."""

    remembers: bool  # whether the place depends on the way to a value, not on the value alone

    def move_to(self, value: float) -> Optional[Vec]:
        """Where the point is at this value; None where it is not defined."""

    def state(self) -> Any:
        """Everything that the next ``move_to`` may depend on."""

    def return_to(self, state: Any) -> None:
        """Put the figure back in that state."""


class Sample:
    """The figure at one value."""

    __slots__ = ("value", "place", "state")

    def __init__(self, value: float, place: Optional[Vec], state: Any) -> None:
        self.value = value
        self.place = place
        self.state = state


SampleRun = List[Sample]


def asked(figure: MovingFigure, value: float) -> Sample:
    place = figure.move_to(value)
    if place is not None and not (math.isfinite(place[0]) and math.isfinite(place[1])):
        place = None
    return Sample(value, place, figure.state())


def asked_from(figure: MovingFigure, here: Sample, value: float) -> Sample:
    figure.return_to(here.state)
    return asked(figure, value)


def with_middles(samples: SampleRun, figure: MovingFigure, start: float) -> SampleRun:
    """The samples with one more in the middle of every two."""
    result = samples[:1]
    for here, there in zip(samples, samples[1:]):
        earlier = here if here.value >= start else there  # on the way from the start
        result += [asked_from(figure, earlier, (here.value + there.value) / 2), there]
    return result


def turn_at(before: Optional[Vec], here: Optional[Vec], there: Optional[Vec]) -> float:
    """The angle by which the path turns here, from 0 to pi; 0 if a place is missing."""
    if before is None or here is None or there is None:
        return 0.0
    ax, ay, bx, by = here[0] - before[0], here[1] - before[1], there[0] - here[0], there[1] - here[1]
    return abs(math.atan2(ax * by - ay * bx, ax * bx + ay * by))


def moves_at_all(places: Sequence[Vec], view_size: float) -> bool:
    """Whether the places are more than one place and rounding, in a figure about as large as the view."""
    if not places:
        return False
    (left, right), (bottom, top) = extent(places)
    largest = max(abs(left), abs(right), abs(bottom), abs(top), view_size)
    return bool(max(right - left, top - bottom) > _NO_SIZE * largest)


class Box:
    """Where most of the path is, and how large that is.

    Attributes:
        center: The middle of it
        size: The larger side
        far: The distance from the center at which a place is on its way to infinity
    """

    def __init__(self, center: Vec, size: float, view_size: float) -> None:
        self.center = center
        self.size = size
        self.far = max(_FAR * size, _FAR_OUT_OF_VIEW * view_size)

    def scale_at(self, place: Vec) -> float:
        """What is large there: the size of the path, and more on a way that leads far from it."""
        return float(max(self.size, abs(place[0] - self.center[0]), abs(place[1] - self.center[1])))

    def leave_out_infinity(self, sample: Sample) -> Sample:
        """The sample; without its place, if that is infinity but for rounding (tan at pi/2)."""
        if sample.place is not None and self.scale_at(sample.place) > _INFINITE * self.size:
            sample.place = None
        return sample

    def reach_of(self, sample: Sample) -> float:
        """How far away it is; a sample without a place is at infinity here, or next to it."""
        return self.scale_at(sample.place) if sample.place is not None else math.inf

    def is_far(self, place: Vec) -> bool:
        return self.scale_at(place) > self.far

    def scale_of(self, here: Vec, there: Vec) -> float:
        return min(self.scale_at(here), self.scale_at(there))


def middle_box(places: Sequence[Vec], view_size: float) -> Box:
    """The box of the middle four fifths, so that a few places far away do not make it large."""
    center: List[float] = []
    middle = whole = 0.0
    for axis in (0, 1):
        numbers = sorted(place[axis] for place in places)
        tenth = len(numbers) // 10
        low, high = numbers[tenth], numbers[-1 - tenth]
        center.append((low + high) / 2)
        middle, whole = max(middle, high - low), max(whole, numbers[-1] - numbers[0])
    return Box((center[0], center[1]), middle if middle > _NO_SIZE * view_size else whole, view_size)
