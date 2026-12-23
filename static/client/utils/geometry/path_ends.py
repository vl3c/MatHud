"""The ends of a sampled path's pieces: where they lead to infinity, and where they only seem to end.

No browser imports.
"""

from __future__ import annotations

import math
from typing import List, Optional

from utils.geometry.path_samples import FLATNESS, SHARP_TURN, Box, MovingFigure, SampleRun, turn_at, with_middles
from utils.geometry.path_shapes import distance

# A turning point far away is a pole, if looking closer this often finds places so many times farther
_POLE_ROUNDS = 12
_POLE_GROWTH = 100.0
# A piece leads to infinity slowly, as ln(x) or 1/sqrt(x) at 0, if it goes about as far or farther each time
# that the distance to its last value is quartered. (Towards the end of sqrt(x) it gets slower and slower)
_SLOW_MULTIPLES = (3.0, 15.0, 63.0, 255.0)
_SLOW_EVENNESS = 0.9


class Ends:
    """The ends of the pieces: whether they go to infinity, or on in the next piece."""

    def __init__(self, box: Box, low: float, high: float) -> None:
        self._box = box
        self._low = low
        self._high = high

    def lead_to_infinity(self, run: SampleRun) -> bool:
        return self._leads_to_infinity(run) or self._leads_to_infinity(run[::-1])

    def without_pinholes(self, runs: List[SampleRun], length: float, width: float) -> List[SampleRun]:
        """The runs, joined where only a single value is missing and the path goes on at the same place."""
        result = runs[:1]
        for run in runs[1:]:
            if self._is_pinhole(result[-1], run, length, width):
                result[-1] = result[-1] + run
            else:
                result.append(run)
        return result

    def _is_pinhole(self, run: SampleRun, following: SampleRun, length: float, width: float) -> bool:
        end, start = run[-1], following[0]
        if end.place is None or start.place is None or distance(end.place, start.place) > length:
            return False
        if start.value - end.value > width:
            return False
        return not self._leads_to_infinity(following) and not self._leads_to_infinity(run[::-1])

    def _leads_to_infinity(self, run: SampleRun) -> bool:
        """Whether the run comes from infinity, at a value where it could have gone on."""
        first = run[0]
        if first.place is None or not self._low < first.value < self._high:
            return False
        return self._box.is_far(first.place) or self._grows_slowly(run)

    def _grows_slowly(self, run: SampleRun) -> bool:
        """Whether it comes from ever farther away, but does not get very far: ln(x) or 1/sqrt(x) from 0."""
        end = run[0].value
        step = abs(run[1].value - end)
        samples = [next((each for each in run if abs(each.value - end) >= m * step), None) for m in _SLOW_MULTIPLES]
        rates: List[float] = []
        for here, there in zip(samples, samples[1:]):
            if here is None or there is None or here is there or here.place is None or there.place is None:
                return False
            quarterings = math.log((abs(there.value - end) + step / 2) / (abs(here.value - end) + step / 2), 4)
            rates.append(float(distance(here.place, there.place)) / quarterings)
        places = [sample.place for sample in samples if sample is not None]
        is_straight = all(turn_at(*places[index : index + 3]) < SHARP_TURN for index in range(len(places) - 2))
        return is_straight and rates[0] > max(_SLOW_EVENNESS * max(rates), FLATNESS * self._box.size)


def split_at_poles(runs: List[SampleRun], figure: MovingFigure, start: float, box: Box) -> List[SampleRun]:
    """The runs, cut where they go to infinity and come back the same way, as 1/x^2 does."""
    result: List[SampleRun] = []
    for run in runs:
        begin = 0
        for index in range(1, len(run) - 1):
            before, here, after = (box.reach_of(sample) for sample in run[index - 1 : index + 2])
            if here > box.far and before <= here > after:
                pole = _pole_near(run[index - 1 : index + 2], figure, start, box)
                if pole is not None:
                    end = index + 1 if pole > run[index].value else index
                    result.append(run[begin:end])
                    begin = end
        result.append(run[begin:])
    return [run for run in result if len(run) > 1]


def _pole_near(around: SampleRun, figure: MovingFigure, start: float, box: Box) -> Optional[float]:
    """The value near the middle one of three samples at which the point is infinitely far away."""
    wanted = _POLE_GROWTH * box.reach_of(around[1])
    for _ in range(_POLE_ROUNDS):
        around = with_middles(around, figure, start)
        index = max(range(len(around)), key=lambda number: box.reach_of(around[number]))
        if box.reach_of(around[index]) > wanted:
            return float(around[index].value)
        around = around[max(0, index - 1) : index + 2]
    return None
