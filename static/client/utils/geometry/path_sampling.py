"""The path of a point while something it depends on moves: sampled closely enough to draw.

The figure is a black box: it is told a value (of a slider, or of a point's place on its curve) and
says where the point is then. First it is asked for evenly spaced values; then, between them, where
the path bends, moves fast, begins or ends. What the figure does may depend on the way it came: a
point on one of two intersections stays on the one it was on. So the values are always walked
through in order, away from the present one, and a stretch that is looked at more closely starts
from the state the figure had at its beginning.

No browser imports.
"""

from __future__ import annotations

import math
from typing import Any, Callable, List, Optional, Protocol, Sequence, Tuple

Vec = Tuple[float, float]
Run = Tuple[Vec, ...]

# Evenly spaced steps over the whole range; and for a rough look, which has to be quick
_STEPS = 80
ROUGH_STEPS = 30
# How often a step is halved: where the path bends; and where it begins, ends or jumps
_BEND_HALVINGS = 5
_END_HALVINGS = 14
# How often the figure is asked at most
_MOST_MOVES = 2000
_MOST_ROUGH_MOVES = 60
# How far a drawn stretch may be from the bent path, for the path's size
_FLATNESS = 6e-4
# A step longer than this part of the size may be a jump
_LONG_STEP = 0.06
# The same for the distance from the path's middle, once that is more than its size
_LONG_STEP_OUTSIDE = 0.25
# Places farther away than this many times the size are on their way to infinity
_FAR = 20.0
# Tolerance, for the path's size, of a path that is a line or a circle
_SAME_SHAPE = 1e-6
_NO_SIZE = 1e-9


class MovingFigure(Protocol):
    """What ``sample_path`` asks: a copy of a figure in which one thing moves."""

    def move_to(self, value: float) -> Optional[Vec]:
        """Where the point is at this value; None where it is not defined."""

    def state(self) -> Any:
        """Everything that the next ``move_to`` may depend on."""

    def return_to(self, state: Any) -> None:
        """Put the figure back in that state."""


class SampledPath:
    """What a point runs through.

    Attributes:
        runs: The pieces without a gap, each in order
        x_range: The smallest and the largest x, without the parts on the way to infinity
        y_range: The same for y
        is_endless: Whether it leads to infinity somewhere
    """

    def __init__(self, runs: Sequence[Run], x_range: Vec, y_range: Vec, is_endless: bool) -> None:
        self.runs: Tuple[Run, ...] = tuple(runs)
        self.x_range = x_range
        self.y_range = y_range
        self.is_endless = is_endless


class _Sample:
    """The figure at one value."""

    __slots__ = ("value", "place", "state")

    def __init__(self, value: float, place: Optional[Vec], state: Any) -> None:
        self.value = value
        self.place = place
        self.state = state


_SampleRun = List[_Sample]


def sample_path(
    figure: MovingFigure, start: float, low: float, high: float, is_rough: bool = False
) -> Optional[SampledPath]:
    """The path for values from low to high.

    Args:
        figure: At ``start`` now, if that is between low and high
        is_rough: Ask for a few places only

    Returns:
        None if the point is nowhere, or always at one place
    """
    start = min(max(start, low), high)
    steps = ROUGH_STEPS if is_rough else _STEPS
    values = [low + (high - low) * step / steps for step in range(steps)] + [high]
    first = _asked(figure, start)
    upward = _chain(figure, first, [value for value in values if value > start])
    downward = _chain(figure, first, [value for value in reversed(values) if value < start])
    places = [sample.place for chain in (downward, upward) for sample in chain if sample.place is not None]
    if not _moves_at_all(places):
        return None
    box = _middle_box(places)
    closer = _CloserLook(figure, box, _MOST_ROUGH_MOVES if is_rough else _MOST_MOVES)
    sampled = _joined(closer.runs_along(downward), closer.runs_along(upward), first.place is not None)
    if not sampled:
        return None
    runs = [tuple(sample.place for sample in run if sample.place is not None) for run in sampled]
    is_endless = any(box.is_far(place) for run in runs for place in run)
    x_range, y_range = [
        (-_highest(sampled, box, lambda place: -place[axis]), _highest(sampled, box, lambda place: place[axis]))
        for axis in (0, 1)
    ]
    return SampledPath(runs, x_range, y_range, is_endless)


def _highest(runs: Sequence[Sequence[_Sample]], box: _Box, height: Callable[[Vec], float]) -> float:
    """The largest height of the places that are not far away. Where the path turns there, it is
    that of the parabola through the three places around the turn.
    """
    best, around = -math.inf, []
    for run in runs:
        for index, sample in enumerate(run):
            if sample.place is not None and not box.is_far(sample.place) and height(sample.place) > best:
                best = height(sample.place)
                around = [(part.value, height(part.place)) for part in run[max(0, index - 1) : index + 2] if part.place]
    return max(best, _top_of_parabola(around)) if len(around) == 3 else best


def _top_of_parabola(points: Sequence[Vec]) -> float:
    """The height of the parabola through three points, of which the middle one is the highest."""
    (t1, h1), (t2, h2), (t3, h3) = points
    before, after = (h2 - h1) / (t2 - t1), (h3 - h2) / (t3 - t2)
    bend = (after - before) / (t3 - t1)
    if bend == 0:
        return h2
    slope = before + bend * (t2 - t1)  # at the middle one
    return h2 - slope * slope / (4 * bend)


def _chain(figure: MovingFigure, first: _Sample, values: Sequence[float]) -> List[_Sample]:
    figure.return_to(first.state)
    return [first] + [_asked(figure, value) for value in values]


def _asked(figure: MovingFigure, value: float) -> _Sample:
    place = figure.move_to(value)
    if place is not None and not (math.isfinite(place[0]) and math.isfinite(place[1])):
        place = None
    return _Sample(value, place, figure.state())


def _joined(downward: List[_SampleRun], upward: List[_SampleRun], share_start: bool) -> List[_SampleRun]:
    """Both ways in one order; they share their first place, if there is a point at the start."""
    runs = [run[::-1] for run in reversed(downward)]
    if share_start:
        runs[-1] = runs[-1] + upward[0][1:]
        upward = upward[1:]
    return [run for run in runs + upward if len(run) > 1]


class _Box:
    """Where most of the path is, and how large that is."""

    def __init__(self, center: Vec, size: float) -> None:
        self.center = center
        self.size = size

    def scale_at(self, place: Vec) -> float:
        """What is large there: the size of the path, and more on a way that leads far from it."""
        return max(self.size, abs(place[0] - self.center[0]), abs(place[1] - self.center[1]))

    def is_far(self, place: Vec) -> bool:
        return self.scale_at(place) > _FAR * self.size


def _middle_box(places: Sequence[Vec]) -> _Box:
    """The box of the middle four fifths, so that a few places far away do not make it large."""
    center: List[float] = []
    middle = whole = 0.0
    for axis in (0, 1):
        numbers = sorted(place[axis] for place in places)
        tenth = len(numbers) // 10
        low, high = numbers[tenth], numbers[-1 - tenth]
        center.append((low + high) / 2)
        middle, whole = max(middle, high - low), max(whole, numbers[-1] - numbers[0])
    return _Box((center[0], center[1]), middle if middle > _NO_SIZE * whole else whole)


class _CloserLook:
    """Halves the steps where the evenly spaced places do not tell how the path runs."""

    def __init__(self, figure: MovingFigure, box: _Box, most_moves: int) -> None:
        self._figure = figure
        self._box = box
        self._moves_left = most_moves
        self._runs: List[_SampleRun] = []
        self._turns_after = False  # whether the path bends where the present even step ends

    def runs_along(self, chain: Sequence[_Sample]) -> List[_SampleRun]:
        """The runs of one way, from its first sample on."""
        self._runs = [[]]
        self._add(chain[0], False)
        previous = current = chain[0]
        for index, known in enumerate(chain[1:], 2):
            self._turns_after = index < len(chain) and self._bends(chain[index].place, known.place, current.place)
            following = known
            if current is not previous:  # looked at more closely: does the figure still get there?
                following = self._ask(current, known.value)
                if _is_same(following.place, known.place, self._box.size):
                    following = known
            previous, current = known, self._go(current, following, 0)
        return [run for run in self._runs if run]

    def _go(self, here: _Sample, there: _Sample, halvings: int) -> _Sample:
        """Add the path from one sample, which is drawn already, to the next; the figure at its end."""
        if self._moves_left > 0 and self._needs_middle(here, there, halvings):
            middle = self._go(here, self._ask(here, (here.value + there.value) / 2), halvings + 1)
            return self._go(middle, self._ask(middle, there.value), halvings + 1)
        self._add(there, self._is_joined(here.place, there.place))
        return there

    def _ask(self, here: _Sample, value: float) -> _Sample:
        self._moves_left -= 1
        self._figure.return_to(here.state)
        return _asked(self._figure, value)

    def _add(self, sample: _Sample, is_joined: bool) -> None:
        if not is_joined and self._runs[-1]:
            self._runs.append([])
        if sample.place is not None:
            self._runs[-1].append(sample)

    def _needs_middle(self, here: _Sample, there: _Sample, halvings: int) -> bool:
        if here.place is None or there.place is None:
            return here.place is not there.place and halvings < _END_HALVINGS
        length = _distance(here.place, there.place)
        if length <= _FLATNESS * self._scale(here.place, there.place):
            return False
        if self._box.is_far(here.place) and self._box.is_far(there.place):
            return False
        if length > self._long_step(here.place, there.place):
            return halvings < _END_HALVINGS
        run = self._runs[-1]
        before = run[-2].place if len(run) > 1 else None
        if halvings >= _BEND_HALVINGS:
            return False
        return self._bends(before, here.place, there.place) or (self._turns_after and halvings == 0)

    def _bends(self, before: Optional[Vec], here: Optional[Vec], there: Optional[Vec]) -> bool:
        """Whether the path may leave the straight line from here to there, as it turns at ``here``."""
        if before is None or here is None or there is None:
            return False
        length, length_before = _distance(here, there), _distance(before, here)
        # The turn of a circle here is for half of both steps
        turn = _turn(before, here, there) * 2 * length / (length + length_before) if length > 0 else 0.0
        return length * turn / 8 > _FLATNESS * self._scale(here, there)

    def _scale(self, here: Vec, there: Vec) -> float:
        return min(self._box.scale_at(here), self._box.scale_at(there))

    def _long_step(self, here: Vec, there: Vec) -> float:
        """How long a step may be before it has to be looked at more closely."""
        outside = min(self._box.scale_at(here), self._box.scale_at(there)) - self._box.size
        return _LONG_STEP * self._box.size + _LONG_STEP_OUTSIDE * outside

    def _is_joined(self, here: Optional[Vec], there: Optional[Vec]) -> bool:
        if here is None or there is None:
            return False
        if self._box.is_far(here) and self._box.is_far(there):
            cx, cy = self._box.center
            return (here[0] - cx) * (there[0] - cx) + (here[1] - cy) * (there[1] - cy) > 0
        # With no more moves left nobody knows, and a gap in a path that goes on would be worse
        return self._moves_left <= 0 or _distance(here, there) <= self._long_step(here, there)


def _is_same(first: Optional[Vec], second: Optional[Vec], size: float) -> bool:
    if first is None or second is None:
        return first is second
    return _distance(first, second) <= _SAME_SHAPE * size


def _turn(before: Vec, here: Vec, there: Vec) -> float:
    """The angle by which the path turns here, from 0 to pi."""
    ax, ay, bx, by = here[0] - before[0], here[1] - before[1], there[0] - here[0], there[1] - here[1]
    return abs(math.atan2(ax * by - ay * bx, ax * bx + ay * by))


# ------------------- What the path is -------------------


def _extent(places: Sequence[Vec]) -> Tuple[Vec, Vec]:
    xs, ys = [x for x, _ in places], [y for _, y in places]
    return (min(xs), max(xs)), (min(ys), max(ys))


def _moves_at_all(places: Sequence[Vec]) -> bool:
    """Whether the places are more than one place and rounding."""
    if not places:
        return False
    (left, right), (bottom, top) = _extent(places)
    largest = max(abs(left), abs(right), abs(bottom), abs(top), _NO_SIZE)
    return max(right - left, top - bottom) > _NO_SIZE * largest


def describe_path(path: SampledPath) -> str:
    """The line or the circle the path runs along; "" for any other path."""
    places = [place for run in path.runs for place in run]
    first = max(places, key=lambda place: _distance(place, places[0]))
    second = max(places, key=lambda place: _distance(place, first))
    size = _distance(first, second)
    dx, dy = (second[0] - first[0]) / size, (second[1] - first[1]) / size

    def beside(place: Vec) -> float:
        return dx * (place[1] - first[1]) - dy * (place[0] - first[0])

    third = max(places, key=lambda place: abs(beside(place)))
    if abs(beside(third)) <= _SAME_SHAPE * size:
        return f"the line {_line_text(first, dx, dy, size)}"
    center = _circle_center(first, second, third)
    radius = _distance(center, first)
    if any(abs(_distance(center, place) - radius) > _SAME_SHAPE * size for place in places):
        return ""
    x, y = (_number(value, radius) for value in center)
    return f"the circle with centre ({x}, {y}) and radius {radius:.6g}"


def _line_text(place: Vec, dx: float, dy: float, size: float) -> str:
    """y = 2x + 1, or x = 3."""
    if abs(dx) <= _SAME_SHAPE:
        return f"x = {_number(place[0], size)}"
    slope = dy / dx
    if abs(slope) <= _SAME_SHAPE:
        return f"y = {_number(place[1], size)}"
    height = _number(place[1] - slope * place[0], size)
    shown = f"{slope:.6g}"
    term = {"1": "x", "-1": "-x"}.get(shown, f"{shown}x")
    if height == "0":
        return f"y = {term}"
    return f"y = {term} {'-' if height[0] == '-' else '+'} {height.lstrip('-')}"


def _distance(first: Vec, second: Vec) -> float:
    return math.hypot(first[0] - second[0], first[1] - second[1])


def _circle_center(first: Vec, second: Vec, third: Vec) -> Vec:
    """The centre of the circle through three places that are on no line."""
    bx, by, cx, cy = second[0] - first[0], second[1] - first[1], third[0] - first[0], third[1] - first[1]
    twice_area = 2 * (bx * cy - by * cx)
    b_squared, c_squared = bx * bx + by * by, cx * cx + cy * cy
    x = (cy * b_squared - by * c_squared) / twice_area
    y = (bx * c_squared - cx * b_squared) / twice_area
    return first[0] + x, first[1] + y


def _number(value: float, size: float) -> str:
    """The number with 6 digits; 0 where it is only a rounding error of a figure of that size."""
    return "0" if abs(value) <= _SAME_SHAPE * size else f"{value:.6g}"
