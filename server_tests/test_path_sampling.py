"""The sampling of a point's path (utils/geometry/path_sampling.py) on figures given by formulas."""

from __future__ import annotations

import math
from typing import Any, Callable, Optional, Tuple

import pytest

from static.client.utils.geometry.path_sampling import SampledPath, sample_path

Vec = Tuple[float, float]


class _Formula:
    """A point at f(t), nowhere where f fails."""

    def __init__(self, place_at: Callable[[float], Vec]) -> None:
        self._place_at = place_at
        self.moves = 0
        self.remembers = False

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
    path = sample_path(_Formula(place_at), start, low, high, 20)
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
    assert _path(place_at, 1, 0, 7).shape == shape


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


_TURN = 6.283185307179586


@pytest.mark.parametrize(
    "height_at, low, high, pieces",
    [
        (lambda t: 1 / t**2, -10, 10, 2),
        (lambda t: 1 / (t - 0.3) ** 2, -10, 10, 2),  # no even step meets this one
        (lambda t: 1 / abs(t), -10, 10, 2),
        (lambda t: 1 / math.cos(t) ** 2, -10, 10, 7),
        (math.tan, 0, _TURN, 3),  # an even step meets pi/2 but for rounding: 1.6e16
        (lambda t: 1 / (t - 0.3), -1, 1, 2),
        (math.log, -10, 10, 1),
        (lambda t: math.log(t - 0.7), 0, 10, 1),
    ],
)
def test_paths_to_infinity(height_at: Callable[[float], float], low: float, high: float, pieces: int) -> None:
    path = _path(lambda t: (t, height_at(t)), 1, low, high)
    assert (path.is_endless, len(path.runs), path.shape) == (True, pieces, "")


@pytest.mark.parametrize("high", [5, 10, 20, 100])
def test_a_slow_way_to_infinity(high: float) -> None:
    for formula in (lambda t: (t, 1 / math.sqrt(t)), lambda t: (t, t ** (-1 / 3)), lambda t: (t * t, math.log(t) ** 2)):
        assert _path(formula, 1.1, 0, high).is_endless


def test_a_pole_far_from_most_of_the_path_is_drawn_until_it_is_out_of_view() -> None:
    path = _path(lambda t: (-6, 1 / (t - 33.3)), 1, 0, 360)
    assert path.is_endless and path.shape == "the line x = -6"
    assert path.y_range[0] < -40 and path.y_range[1] > 40


@pytest.mark.parametrize("start", [0.3, 2.1, -0.6, 0.1 + 0.2])
def test_a_start_that_is_an_even_value_but_for_rounding(start: float) -> None:
    for formula in (lambda t: (t, math.sin(20 * t)), lambda t: (math.cos(t), math.sin(30 * t))):
        assert len(_path(formula, start, -3, 3).runs) == 1
    assert len(_path(lambda t: (t, math.floor(10 * t)), start, -3, 3).runs) == 60


def test_a_range_with_hardly_any_numbers_in_it() -> None:
    assert len(_path(lambda t: ((t - 1) * 1e13, 0.0), 1, 1, 1 + 1e-13).runs) == 1


def test_a_tip_in_the_first_step() -> None:
    path = _path(lambda t: (math.sin(t) / (1 + 0.9 * math.cos(t)), math.atan(t)), 1, -10, 10)
    assert max(x for run in path.runs for x, _ in run) == pytest.approx(2.2942, abs=0.002)


def test_a_flat_arc_of_a_parabola_is_not_called_a_circle() -> None:
    assert _path(lambda t: (t, 1000 * math.sqrt(t)), 1, 0, 10).shape == ""


def test_a_hyperbola_with_its_parameter_over_a_full_turn() -> None:
    path = _path(lambda t: (2 / math.cos(t), 2 * math.tan(t)), 1, 0, _TURN)
    assert (path.is_endless, len(path.runs), path.shape) == (True, 2, "")


@pytest.mark.parametrize(
    "height_at",
    [
        lambda t: math.sqrt(t - 0.7),
        lambda t: 1 / (t * t + 0.01),
        lambda t: math.sin(1 / t),
        lambda t: t * math.log(t),
        lambda t: math.pow(t, 0.1),
        lambda t: math.pow(t, 1 / 3),
        lambda t: t**8,
    ],
)
def test_paths_that_only_seem_endless(height_at: Callable[[float], float]) -> None:
    assert not _path(lambda t: (t, height_at(t)), 1, -10, 10).is_endless


def test_bends_are_drawn_smoothly() -> None:
    """Between two places the path is never farther from the drawn line than an eye can see."""

    def place_at(t: float) -> Vec:
        return 5 * math.cos(3 * t), 5 * math.sin(7 * t)

    [run] = _path(place_at, 0, 0, 2 * math.pi).runs
    exact = [place_at(k * math.pi / 5000) for k in range(10000)]
    assert max(min(_distance(place, a, b) for a, b in zip(run, run[1:])) for place in exact[::7]) < 0.02


@pytest.mark.parametrize(
    "place_at, low, high",
    [
        (lambda t: (4 * math.sin(3 * t), 3 * math.sin(5 * t)), -10, 10),
        (lambda t: (math.cos(t), math.sin(t)), 0, 100),
        (lambda t: (t, math.sin(8 * math.pi * t)), -10, 10),  # the even steps all fall on y = 0
        (lambda t: (t, math.sin(t)), -100, 100),  # much larger than the screen
    ],
)
def test_many_turns_are_drawn_smoothly(place_at: Callable[[float], Vec], low: float, high: float) -> None:
    path = sample_path(_Formula(place_at), 1, low, high, view_size=20)
    assert path is not None
    [run] = path.runs
    exact = [place_at(low + (high - low) * (k + 0.37) / 500) for k in range(500)]
    assert max(min(_distance(place, a, b) for a, b in zip(run, run[1:])) for place in exact) < 0.08


@pytest.mark.parametrize(
    "place_at, pieces",
    [
        (lambda t: (t, math.copysign(0.5, t)), 2),
        (lambda t: (t, t - math.floor(t)), 20),
        (lambda t: (t, t + 2 if t < 0 else t * t - 1), 2),
        (lambda t: (t, math.copysign(abs(t) ** (1 / 3), t)), 1),  # upright, but no jump
        (lambda t: (math.cos(t), max(-0.5, math.sin(t))), 1),
    ],
)
def test_small_jumps_are_gaps(place_at: Callable[[float], Vec], pieces: int) -> None:
    assert len(_path(place_at, 1, -10, 10).runs) == pieces


@pytest.mark.parametrize(
    "height_at, lowest, highest",
    [
        (lambda t: math.sqrt(abs(t)), 0, math.sqrt(10)),
        (lambda t: t**4 - 4 * t**2, -4, 9600),
        (lambda t: 3 - abs(t - 0.05), -7.05, 3),
        (lambda t: math.copysign(0.5, t), -0.5, 0.5),
        (lambda t: 10**t, 0, 1e10),  # large is not infinite
    ],
)
def test_the_highest_and_the_lowest_place(height_at: Callable[[float], float], lowest: float, highest: float) -> None:
    path = _path(lambda t: (t, height_at(t)), 1, -10, 10)
    assert path.y_range == pytest.approx((lowest, highest), rel=1e-4, abs=1e-4)
    assert not path.is_endless and path.shape == ""


@pytest.mark.parametrize(
    "place_at, tip",
    [
        (lambda t: (t, abs(t * t - 3)), (-math.sqrt(3), 0)),
        (lambda t: (t, 10 * abs(t - 1.1)), (1.1, 0)),
        (lambda t: (t, 2 * math.sqrt(abs(t - 1.1))), (1.1, 0)),
        (lambda t: (t, 3 * math.exp(-50 * (t - 1.1) ** 2)), (1.1, 3)),
    ],
)
def test_sharp_corners_and_narrow_peaks_are_drawn_to_the_tip(place_at: Callable[[float], Vec], tip: Vec) -> None:
    [run] = _path(place_at, 1, -10, 10).runs
    assert min(_distance(tip, a, b) for a, b in zip(run, run[1:])) < 0.05


def test_a_single_missing_value_is_no_gap() -> None:
    assert len(_path(lambda t: (t, math.sin(t) / t), 1, -10, 10).runs) == 1
    assert len(_path(lambda t: (t, t if abs(t) > 0.1 else math.sqrt(-1)), 1, -10, 10).runs) == 2


def test_the_seam_of_a_closed_path_is_no_gap() -> None:
    """Round a circle, of which a part is missing: one piece, wherever the walk begins."""

    def place_at(t: float) -> Vec:
        return math.cos(t), math.sin(t) + math.sqrt(math.cos(t) - 0.5) * 0

    assert len(_path(place_at, 0.2, 0.2 - 2 * math.pi, 0.2).runs) == 1


def test_a_point_that_does_not_move_has_no_path() -> None:
    assert sample_path(_Formula(lambda t: (1.0 + 1e-16 * math.sin(1e5 * t), 2.0)), 0, -1, 1, 20) is None
    assert sample_path(_Formula(lambda t: (math.sqrt(-1), 0.0)), 0, -1, 1, 20) is None
    at_the_origin = _Formula(lambda t: (math.cos(t) ** 2 + math.sin(t) ** 2 - 1, 0.0))
    assert sample_path(at_the_origin, 1, -10, 10, 20) is None


def test_a_wild_path_does_not_take_forever() -> None:
    figure = _Formula(lambda t: (t, math.sin(300 * t)))
    path = sample_path(figure, 0, -10, 10, 20)
    assert path is not None and figure.moves < 4600


def test_a_figure_that_remembers_its_way_is_walked_in_order() -> None:
    """The point stays on the side it is on until the value passes 1, and looking closer does not disturb it."""

    class _Remembers(_Formula):
        def __init__(self) -> None:
            super().__init__(lambda t: (t, 0.0))
            self.last, self.side = 0.0, 1.0
            self.remembers = True

        def move_to(self, value: float) -> Optional[Vec]:
            if self.last < 1 <= value:
                self.side = -self.side
            self.last = value
            return value, self.side * (2 + abs(value - 0.5))

        def state(self) -> Any:
            return self.last, self.side

        def return_to(self, state: Any) -> None:
            self.last, self.side = state

    path = sample_path(_Remembers(), 0, -3, 3, 20)
    assert path is not None
    assert [all(y > 0 for _, y in run) for run in path.runs] == [True, False]


def _distance(place: Vec, first: Vec, second: Vec) -> float:
    dx, dy = second[0] - first[0], second[1] - first[1]
    squared = dx * dx + dy * dy
    along = ((place[0] - first[0]) * dx + (place[1] - first[1]) * dy) / squared if squared else 0.0
    along = max(0.0, min(1.0, along))
    return math.hypot(place[0] - first[0] - along * dx, place[1] - first[1] - along * dy)
