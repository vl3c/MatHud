"""The sampling of a point's path (utils/geometry/path_sampling.py) on figures given by formulas."""

from __future__ import annotations

import math
from typing import Any, Callable, Optional, Tuple

import pytest

from static.client.utils.geometry.path_sampling import SampledPath, describe_path, sample_path

Vec = Tuple[float, float]


class _Formula:
    """A point at f(t), nowhere where f fails."""

    def __init__(self, place_at: Callable[[float], Vec]) -> None:
        self._place_at = place_at
        self.moves = 0

    def move_to(self, value: float) -> Optional[Vec]:
        self.moves += 1
        try:
            return self._place_at(value)
        except (ValueError, ZeroDivisionError):
            return None

    def state(self) -> Any:
        return None

    def return_to(self, state: Any) -> None:
        return None


def _path(place_at: Callable[[float], Vec], start: float, low: float, high: float) -> SampledPath:
    path = sample_path(_Formula(place_at), start, low, high)
    assert path is not None
    return path


@pytest.mark.parametrize(
    "place_at, shape",
    [
        (lambda t: (3 * math.cos(t) + 1, 3 * math.sin(t)), "the circle with centre (1, 0) and radius 3"),
        (lambda t: (t, 2 * t - 1), "the line y = 2x - 1"),
        (lambda t: (3, t), "the line x = 3"),
        (lambda t: (math.sin(t), -math.sin(t)), "the line y = -x"),
        (lambda t: (t, t * t), ""),
    ],
)
def test_lines_and_circles_are_recognized(place_at: Callable[[float], Vec], shape: str) -> None:
    assert describe_path(_path(place_at, 1, 0, 7)) == shape


def test_the_path_is_in_order_through_the_present_value() -> None:
    path = _path(lambda t: (t, t * t), 0.123, -2, 2)
    [run] = path.runs
    assert run[0] == (-2, 4) and run[-1] == (2, 4)
    assert (0.123, 0.123**2) in run
    assert [x for x, _ in run] == sorted(x for x, _ in run)


def test_it_begins_where_the_point_begins_to_exist() -> None:
    [run] = _path(lambda t: (t, math.sqrt(t - 0.7)), 2, -3, 3).runs
    assert run[0][0] == pytest.approx(0.7, abs=1e-5)


def test_a_jump_leaves_a_gap() -> None:
    first, second = _path(lambda t: (t, 1.0 if t > 0.303 else -1.0), 1, -10, 10).runs
    assert {y for _, y in first} == {-1.0} and {y for _, y in second} == {1.0}
    assert first[-1][0] == pytest.approx(0.303, abs=1e-3) == second[0][0]


def test_a_pole_leads_to_infinity_on_both_sides() -> None:
    path = _path(lambda t: (t, 1 / (t - 0.013)), 1, -10, 10)
    assert path.is_endless and len(path.runs) == 2
    assert path.runs[0][-1][1] < -100 and path.runs[1][0][1] > 100


def test_bends_are_drawn_smoothly() -> None:
    """Between two places the path is never farther from the drawn line than an eye can see."""

    def place_at(t: float) -> Vec:
        return 5 * math.cos(3 * t), 5 * math.sin(7 * t)

    [run] = _path(place_at, 0, 0, 2 * math.pi).runs
    exact = [place_at(k * math.pi / 5000) for k in range(10000)]
    assert max(min(_distance(place, a, b) for a, b in zip(run, run[1:])) for place in exact[::7]) < 0.02


def test_a_point_that_does_not_move_has_no_path() -> None:
    assert sample_path(_Formula(lambda t: (1.0 + 1e-16 * math.sin(1e5 * t), 2.0)), 0, -1, 1) is None
    assert sample_path(_Formula(lambda t: (math.sqrt(-1), 0.0)), 0, -1, 1) is None


def test_a_wild_path_does_not_take_forever() -> None:
    figure = _Formula(lambda t: (t, math.sin(300 * t)))
    path = sample_path(figure, 0, -10, 10)
    assert path is not None and figure.moves < 2500


def test_a_figure_that_remembers_its_way_is_walked_in_order() -> None:
    """The point stays on the side it is on until the value passes 1, and looking closer does not disturb it."""

    class _Remembers(_Formula):
        def __init__(self) -> None:
            super().__init__(lambda t: (t, 0.0))
            self.last, self.side = 0.0, 1.0

        def move_to(self, value: float) -> Optional[Vec]:
            if self.last < 1 <= value:
                self.side = -self.side
            self.last = value
            return value, self.side * (2 + abs(value - 0.5))

        def state(self) -> Any:
            return self.last, self.side

        def return_to(self, state: Any) -> None:
            self.last, self.side = state

    path = sample_path(_Remembers(), 0, -3, 3)
    assert path is not None
    assert [all(y > 0 for _, y in run) for run in path.runs] == [True, False]


def _distance(place: Vec, first: Vec, second: Vec) -> float:
    dx, dy = second[0] - first[0], second[1] - first[1]
    squared = dx * dx + dy * dy
    along = ((place[0] - first[0]) * dx + (place[1] - first[1]) * dy) / squared if squared else 0.0
    along = max(0.0, min(1.0, along))
    return math.hypot(place[0] - first[0] - along * dx, place[1] - first[1] - along * dy)
