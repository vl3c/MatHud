"""The path of a point while something it depends on moves: sampled closely enough to draw.

The figure is a black box: it is told a value (of a slider, or of a point's place on its curve) and
says where the point is then. First it is asked for evenly spaced values; then, between them, where
the path bends, moves fast, begins, ends or jumps. What the figure does may depend on the way it
came: a point on one of two intersections stays on the one it was on. So the values are always
walked through in order, away from the present one, and a stretch that is looked at more closely
starts from the state the figure had at its beginning.

No browser imports.
"""

from __future__ import annotations

import math
from typing import Any, Callable, List, Optional, Protocol, Sequence, Tuple

Vec = Tuple[float, float]
Run = Tuple[Vec, ...]


class _Detail:
    """How closely a path is looked at.

    Attributes:
        steps: Evenly spaced steps over the whole range
        bend_halvings: How often a step is halved where the path bends or moves fast
        end_halvings: The same where it begins, ends or jumps
        deep_moves: How many halvings beyond ``bend_halvings`` there may be in all
        corner_moves: The same for those that look for a corner
    """

    def __init__(self, steps: int, bend_halvings: int, end_halvings: int, deep_moves: int, corner_moves: int) -> None:
        self.steps = steps
        self.bend_halvings = bend_halvings
        self.end_halvings = end_halvings
        self.deep_moves = deep_moves
        self.corner_moves = corner_moves


_FINE = _Detail(80, 5, 14, 1500, 400)
# Each halving of a figure that remembers its way costs two moves
_FINE_WITH_MEMORY = _Detail(80, 4, 14, 600, 100)
_ROUGH = _Detail(30, 1, 5, 40, 0)
# About how many moves a rough look takes
ROUGH_MOVES = 60
# How far a drawn stretch may be from the bent path, for the size of the path or, if that is smaller,
# of what the screen shows
_FLATNESS = 6e-4
# A turn of more than this (in radians) may be a corner, which a step can cut off far more than a bend
_SHARP_TURN = 0.5
# A step longer than this part of the size is looked at more closely
_LONG_STEP = 0.06
# A halving that leaves more than this part of a step on one side found no way through it. After
# this many in a row it is a jump, if about as much of it is left as there was at first
_BARELY_SHORTER = 0.8
_JUMP_HALVINGS = 4
_LEFT_OF_A_JUMP = 0.6
# A gap narrower than this part of an even step is a single missing value
_PINHOLE = 1e-3
# Waves that fit between the evenly spaced places are found by asking off the middle of some steps
_PROBED_STEPS = 6
_PROBE = 0.382
_WAVE_HALVINGS = 3
# How often, and how exactly, the highest place is looked for
_TOP_ROUNDS = 12
# The same where it is the end of a piece, unless a higher one turns up
_END_ROUNDS = 3
_TOP_TOLERANCE = 1e-5
# Places farther away than this many times the size are on their way to infinity
_FAR = 20.0
# Tolerance, for the path's size, of a path that is a line or a circle
_SAME_SHAPE = 1e-6
_ROUNDING = 1e-11
_LARGEST_LINE = 1e9
_LINE_PARTS = 8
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


class SampledPath:
    """What a point runs through.

    Attributes:
        runs: The pieces without a gap, each in order
        x_range: The smallest and the largest x, without the parts on their way to infinity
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
    figure: MovingFigure,
    start: float,
    low: float,
    high: float,
    view_size: float,
    is_rough: bool = False,
) -> Optional[SampledPath]:
    """The path of the figure's point for the values from low to high.

    Args:
        figure: At ``start`` now, if that is between low and high
        view_size: How much the screen shows, so that a much larger path is not drawn coarsely there, and
            a point that only trembles by rounding is known to stand still
        is_rough: Ask for a few places only

    Returns:
        None if the point is nowhere, or always at one place
    """
    start = min(max(start, low), high)
    detail = _ROUGH if is_rough else _FINE_WITH_MEMORY if figure.remembers else _FINE
    values = [low + (high - low) * step / detail.steps for step in range(detail.steps)] + [high]
    first = _asked(figure, start)
    upward = _chain(figure, first, [value for value in values if value > start])
    downward = _chain(figure, first, [value for value in reversed(values) if value < start])
    places = [sample.place for chain in (downward, upward) for sample in chain if sample.place is not None]
    if not _moves_at_all(places, view_size):
        return None
    box = _middle_box(places)
    closer = _CloserLook(figure, box, detail, _FLATNESS * min(1.0, view_size / box.size))
    if not is_rough:
        closer.look_for_waves(downward)
        closer.look_for_waves(upward)
    ways = closer.runs_along(downward, upward[1:2]), closer.runs_along(upward, downward[1:2])
    sampled = _without_pinholes(
        _joined(*ways, first.place is not None), _FLATNESS * box.size, (high - low) / detail.steps * _PINHOLE
    )
    if not sampled:
        return None
    is_endless = any(
        box.is_far(sample.place) and low < sample.value < high
        for run in sampled
        for sample in (run[0], run[-1])
        if sample.place is not None
    )
    top = _Top(figure, start, box if is_endless else None, 0 if is_rough else _TOP_ROUNDS)
    x_range = (-top.height(sampled, 0, -1.0), top.height(sampled, 0, 1.0))
    y_range = (-top.height(sampled, 1, -1.0), top.height(sampled, 1, 1.0))
    runs = _closed([tuple(sample.place for sample in run if sample.place is not None) for run in sampled], box.size)
    return SampledPath(runs, x_range, y_range, is_endless)


def _chain(figure: MovingFigure, first: _Sample, values: Sequence[float]) -> List[_Sample]:
    figure.return_to(first.state)
    return [first] + [_asked(figure, value) for value in values]


def _asked(figure: MovingFigure, value: float) -> _Sample:
    place = figure.move_to(value)
    if place is not None and not (math.isfinite(place[0]) and math.isfinite(place[1])):
        place = None
    return _Sample(value, place, figure.state())


def _asked_from(figure: MovingFigure, here: _Sample, value: float) -> _Sample:
    figure.return_to(here.state)
    return _asked(figure, value)


def _joined(downward: List[_SampleRun], upward: List[_SampleRun], share_start: bool) -> List[_SampleRun]:
    """Both ways in one order; they share their first place, if there is a point at the start."""
    runs = [run[::-1] for run in reversed(downward)]
    if share_start:
        runs[-1] = runs[-1] + upward[0][1:]
        upward = upward[1:]
    return [run for run in runs + upward if len(run) > 1]


def _without_pinholes(runs: List[_SampleRun], length: float, width: float) -> List[_SampleRun]:
    """The runs, joined where only a single value is missing and the path goes on at the same place."""
    result = runs[:1]
    for run in runs[1:]:
        end, start = result[-1][-1], run[0]
        is_near = end.place is not None and start.place is not None and _distance(end.place, start.place) <= length
        if is_near and start.value - end.value <= width:
            result[-1] = result[-1] + run
        else:
            result.append(run)
    return result


def _closed(runs: List[Run], size: float) -> List[Run]:
    """The runs, with the last one going on in the first where the path ends as it begins."""
    if len(runs) > 1 and _is_same(runs[-1][-1], runs[0][0], size):
        return [runs[-1] + runs[0][1:]] + runs[1:-1]
    return runs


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

    def scale_of(self, here: Vec, there: Vec) -> float:
        return min(self.scale_at(here), self.scale_at(there))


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


class _Step:
    """From one sample to the next, and what halving it has shown so far.

    Attributes:
        turn_after: The angle by which the path turns where the step ends, as far as known
        halvings: How often an even step was halved to get here
        length: From place to place; 0 where one is missing
        stuck: How many halvings in a row hardly made it shorter
        stuck_length: How long it was before those
    """

    def __init__(self, here: _Sample, there: _Sample, turn_after: float, parent: Optional["_Step"] = None) -> None:
        self.here = here
        self.there = there
        self.turn_after = turn_after
        self.length: float = _distance(here.place, there.place) if here.place and there.place else 0.0
        self.halvings: int = 0
        self.stuck: int = 0
        self.stuck_length: float = self.length
        if parent is not None:
            self.halvings = parent.halvings + 1
            if parent.length > 0 and self.length > _BARELY_SHORTER * parent.length:
                self.stuck, self.stuck_length = parent.stuck + 1, parent.stuck_length

    @property
    def is_a_jump(self) -> bool:
        return self.stuck >= _JUMP_HALVINGS and self.length > _LEFT_OF_A_JUMP * self.stuck_length


class _CloserLook:
    """Halves the steps where the evenly spaced places do not tell how the path runs."""

    def __init__(self, figure: MovingFigure, box: _Box, detail: _Detail, flatness: float) -> None:
        self._figure = figure
        self._box = box
        self._detail = detail
        self._flatness = flatness
        self._deep_moves_left = detail.deep_moves
        self._corner_moves_left = detail.corner_moves
        self._least_halvings = 0
        self._runs: List[_SampleRun] = []
        self._before: Optional[_Sample] = None  # the one before the first one of a way

    def look_for_waves(self, chain: Sequence[_Sample]) -> None:
        """Halve every step if some of the evenly spaced places hide a wave between them."""
        for here, there in list(zip(chain, chain[1:]))[::_PROBED_STEPS]:
            if here.place is None or there.place is None:
                continue
            between = _asked_from(self._figure, here, here.value + _PROBE * (there.value - here.value)).place
            bent = _FLATNESS * self._box.scale_of(here.place, there.place) + _distance(here.place, there.place)
            if between is not None and _distance(here.place, between) > 2 * bent:
                self._least_halvings = _WAVE_HALVINGS
                return

    def runs_along(self, chain: Sequence[_Sample], other_way: Sequence[_Sample]) -> List[_SampleRun]:
        """The runs of one way, from its first sample on; the other way begins with ``other_way``."""
        self._runs = [[]]
        self._before = other_way[0] if other_way else None
        self._add(chain[0], False)
        previous = current = chain[0]
        for index, known in enumerate(chain[1:], 2):
            turn_after = _turn(current.place, known.place, chain[index].place) if index < len(chain) else 0.0
            following = known
            if current is not previous:  # looked at more closely: does the figure still get there?
                following = self._again(current, known)
            previous, current = known, self._go(_Step(current, following, turn_after))
        return [run for run in self._runs if run]

    def _go(self, step: _Step) -> _Sample:
        """Add the path of a step, whose beginning is drawn already; the figure at its end."""
        here, there = step.here, step.there
        if self._needs_middle(step):
            self._count(step)
            middle = _asked_from(self._figure, here, (here.value + there.value) / 2)
            turn = _turn(here.place, middle.place, there.place)
            reached = self._go(_Step(here, middle, turn, step))
            return self._go(_Step(reached, self._again(reached, there), _turn_after_half(step), step))
        self._add(there, self._is_joined(step))
        return there

    def _count(self, step: _Step) -> None:
        if step.halvings >= self._detail.bend_halvings:
            is_at_a_corner = step.length > 0 and not step.stuck
            self._corner_moves_left -= is_at_a_corner
            self._deep_moves_left -= not is_at_a_corner

    def _again(self, here: _Sample, known: _Sample) -> _Sample:
        """The known sample, or the figure's other one at its value when it comes from here."""
        if not self._figure.remembers:
            return known
        asked = _asked_from(self._figure, here, known.value)
        return known if _is_same(asked.place, known.place, self._box.size) else asked

    def _add(self, sample: _Sample, is_joined: bool) -> None:
        if not is_joined and self._runs[-1]:
            self._runs.append([])
        if sample.place is not None:
            self._runs[-1].append(sample)

    def _needs_middle(self, step: _Step) -> bool:
        here, there = step.here.place, step.there.place
        if step.halvings >= self._detail.end_halvings or (here is None and there is None):
            return False
        is_deep = step.halvings >= self._detail.bend_halvings
        if here is None or there is None:
            return not is_deep or self._deep_moves_left > 0
        if step.halvings < self._least_halvings:
            return True
        if step.length <= self._flatness * self._box.scale_of(here, there):
            return False
        if self._box.is_far(here) and self._box.is_far(there):
            return False
        if step.stuck:
            return not is_deep or self._deep_moves_left > 0
        length, turn = self._length_and_turn(step)
        is_sharp = turn > _SHARP_TURN
        leaves_the_line = length * turn / (4 if is_sharp else 8) > self._flatness * self._box.scale_of(here, there)
        if is_deep:
            return is_sharp and leaves_the_line and self._corner_moves_left > 0
        return leaves_the_line or step.length > _LONG_STEP * self._box.scale_of(here, there)

    def _length_and_turn(self, step: _Step) -> Tuple[float, float]:
        """About how far the path runs in the step, and by which angle it turns there."""
        run = self._runs[-1]
        before = run[-2] if len(run) > 1 else self._before if len(self._runs) == 1 else None
        if before is None or before.place is None or step.here.place is None or step.length == 0:
            return step.length, step.turn_after
        length_before = _distance(before.place, step.here.place)
        turn = _turn(before.place, step.here.place, step.there.place)
        # On a circle this turn is for half of both steps, so a long step after a short one turns more
        turn = max(turn * max(1.0, 2 * step.length / (step.length + length_before)), step.turn_after)
        if turn <= _SHARP_TURN:
            return step.length, turn
        # Into a corner and back out of it, the two ends are close together: it runs on as fast as before
        share = abs(step.there.value - step.here.value) / abs(step.here.value - before.value)
        return max(step.length, length_before * share), turn

    def _is_joined(self, step: _Step) -> bool:
        here, there = step.here.place, step.there.place
        if here is None or there is None:
            return False
        if self._box.is_far(here) and self._box.is_far(there):
            cx, cy = self._box.center
            return (here[0] - cx) * (there[0] - cx) + (here[1] - cy) * (there[1] - cy) > 0
        return not step.is_a_jump


class _Top:
    """Looks for the highest place, also between the sampled ones.

    With a box, the places far away from it do not count.
    """

    def __init__(self, figure: MovingFigure, start: float, box: Optional[_Box], rounds: int) -> None:
        self._figure = figure
        self._start = start
        self._box = box
        self._rounds = rounds

    def height(self, runs: Sequence[_SampleRun], axis: int, sign: float) -> float:
        """The largest x or y (axis 0 or 1), times the sign."""

        def height_of(sample: _Sample) -> float:
            if sample.place is None or (self._box is not None and self._box.is_far(sample.place)):
                return -math.inf
            return sign * sample.place[axis]

        best, around = -math.inf, []
        for run in runs:
            for index, sample in enumerate(run):
                if height_of(sample) > best:
                    best, around = height_of(sample), run[max(0, index - 1) : index + 2]
        unchanged = 0
        for _ in range(self._rounds):
            lowest = min(height_of(sample) for sample in around)
            is_an_end = len(around) == 2 and unchanged >= _END_ROUNDS
            if is_an_end or best - lowest <= _TOP_TOLERANCE * abs(best):
                break
            around = self._closer(around)
            index = max(range(len(around)), key=lambda number: height_of(around[number]))
            unchanged = unchanged + 1 if height_of(around[index]) == best else 0
            best = height_of(around[index])
            around = around[max(0, index - 1) : index + 2]
        return best

    def _closer(self, samples: _SampleRun) -> _SampleRun:
        """The samples with one more in the middle of every two."""
        result = samples[:1]
        for here, there in zip(samples, samples[1:]):
            earlier = here if here.value >= self._start else there  # on the way from the start
            result += [_asked_from(self._figure, earlier, (here.value + there.value) / 2), there]
        return result


def _turn_after_half(step: _Step) -> float:
    """The turn at the end of a step's second half: a bend turns by half as much between steps of
    half the length, a corner by as much as before."""
    return step.turn_after if step.turn_after > _SHARP_TURN else step.turn_after / 2


def _is_same(first: Optional[Vec], second: Optional[Vec], size: float) -> bool:
    if first is None or second is None:
        return first is second
    return _distance(first, second) <= _SAME_SHAPE * size


def _turn(before: Optional[Vec], here: Optional[Vec], there: Optional[Vec]) -> float:
    """The angle by which the path turns here, from 0 to pi; 0 if a place is missing."""
    if before is None or here is None or there is None:
        return 0.0
    ax, ay, bx, by = here[0] - before[0], here[1] - before[1], there[0] - here[0], there[1] - here[1]
    return abs(math.atan2(ax * by - ay * bx, ax * bx + ay * by))


# ------------------- What the path is -------------------


def _extent(places: Sequence[Vec]) -> Tuple[Vec, Vec]:
    xs, ys = [x for x, _ in places], [y for _, y in places]
    return (min(xs), max(xs)), (min(ys), max(ys))


def _moves_at_all(places: Sequence[Vec], view_size: float) -> bool:
    """Whether the places are more than one place and rounding, in a figure about as large as the view."""
    if not places:
        return False
    (left, right), (bottom, top) = _extent(places)
    largest = max(abs(left), abs(right), abs(bottom), abs(top), view_size)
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
        is_line = size < _LARGEST_LINE and all(_is_flat(run, beside, size) for run in path.runs)
        return f"the line {_line_text(first, dx, dy, size)}" if is_line else ""
    center = _circle_center(first, second, third)
    radius = _distance(center, first)
    if any(abs(_distance(center, place) - radius) > _SAME_SHAPE * size for place in places):
        return ""
    x, y = (_number(value, radius) for value in center)
    return f"the circle with centre ({x}, {y}) and radius {radius:.6g}"


def _is_flat(run: Run, beside: Callable[[Vec], float], size: float) -> bool:
    """Whether every part of the run keeps to the line for its own size: 10^x looks like x = 0 as a whole."""
    length = max(2, math.ceil(len(run) / _LINE_PARTS))
    for index in range(0, len(run), length):
        part = run[index : index + length]
        (left, right), (bottom, top) = _extent(part)
        allowed = _SAME_SHAPE * max(right - left, top - bottom) + _ROUNDING * size
        if any(abs(beside(place)) > allowed for place in part):
            return False
    return True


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
