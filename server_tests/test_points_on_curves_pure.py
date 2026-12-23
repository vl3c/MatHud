"""Points on curves (static/client/utils/geometry/points_on_curves.py): places and slides."""

from __future__ import annotations

import math
import random
from types import SimpleNamespace
from typing import Any, List, Tuple

import pytest

from server_tests import client_renderer  # noqa: F401  # a browser stub, and static/client on the path

from drawables.circle_arc import arc_start_and_sweep
from utils.geometry.points_on_curves import place_on_curve, slid_parameter


def curve(class_name: str, **attributes: Any) -> Any:
    return SimpleNamespace(get_class_name=lambda: class_name, name="k", **attributes)


def arc(start: float, end: float, major: bool) -> Any:
    ends = [(3 * math.cos(angle), 3 * math.sin(angle)) for angle in (start, end)]
    return curve(
        "CircleArc",
        center_x=0.0,
        center_y=0.0,
        radius=3.0,
        start_and_sweep=lambda: arc_start_and_sweep((0.0, 0.0), ends[0], ends[1], major),
    )


CENTER = SimpleNamespace(x=1.0, y=-2.0)
# The inputs, and the range of the parameter
CURVES: List[Tuple[List[Any], float, float]] = [
    ([(1.0, 2.0), (5.0, -1.0)], 0.0, 1.0),
    ([curve("Circle", center=CENTER, radius=3.0)], 0.0, 2 * math.pi),
    ([curve("Ellipse", center=CENTER, radius_x=5.0, radius_y=0.5, rotation_angle=30.0)], 0.0, 2 * math.pi),
    ([curve("ParametricFunction", t_min=-1.0, t_max=6.0, evaluate=lambda t: (math.cos(t), t * t / 9))], -1.0, 6.0),
    ([curve("PolarFunction", t_min=0.0, t_max=6.0, evaluate=lambda t: (t * math.cos(t), t * math.sin(t)))], 0.0, 6.0),
    ([arc(0.5, 2.0, False)], 0.5, 2.0),
    ([arc(2.0, 0.5, True)], 2.0, 0.5 + 2 * math.pi),
]


@pytest.mark.parametrize("inputs, low, high", CURVES)
def test_a_moved_point_slides_to_the_nearest_place(inputs: List[Any], low: float, high: float) -> None:
    chooser = random.Random(7)
    places = [place_on_curve(inputs, low + (high - low) * index / 5000) for index in range(5001)]
    for _ in range(60):
        moved_to = (chooser.uniform(-8, 8), chooser.uniform(-8, 8))
        slid = place_on_curve(inputs, slid_parameter(inputs, moved_to, low))
        nearest = min(math.dist(place, moved_to) for place in places)
        assert math.dist(slid, moved_to) <= nearest + 1e-12


@pytest.mark.parametrize("inputs, low, high", CURVES)
def test_a_point_moved_along_its_curve_goes_exactly_there(inputs: List[Any], low: float, high: float) -> None:
    for index in range(41):
        place = place_on_curve(inputs, low + (high - low) * index / 40)
        assert math.dist(place_on_curve(inputs, slid_parameter(inputs, place, low)), place) < 1e-9


def test_a_place_that_is_as_near_as_any_is_kept() -> None:
    [circle] = CURVES[1][0]
    assert slid_parameter([circle], (CENTER.x, CENTER.y), 1.25) == 1.25
    closed = curve("ParametricFunction", t_min=0.0, t_max=4.0, evaluate=lambda t: (abs(t - 2), 0.0))
    assert slid_parameter([closed], (1.0, 0.0), 3.0) == 3.0


def test_on_a_function_the_x_is_kept_within_its_range() -> None:
    graph = curve("Function", left_bound=-2.0, right_bound=None, function=lambda x: x * x)
    assert slid_parameter([graph], (1.5, 100.0), 0.0) == 1.5
    assert slid_parameter([graph], (-7.0, 0.0), 0.0) == -2.0
    assert place_on_curve([graph], 3.0) == (3.0, 9.0)


@pytest.mark.parametrize(
    "inputs, parameter, reason",
    [
        ([(0.0, 0.0), (1.0, 0.0)], 1.2, "the segment runs from 0 to 1 only, so it has no point at t = 1.2"),
        ([curve("Function", left_bound=None, right_bound=4.0, function=abs)], 5.0, "k runs to 4 only"),
        ([curve("Function", left_bound=None, right_bound=None, function=lambda x: 1 / x)], 0.0, "k has no value"),
        ([curve("PolarFunction", t_min=0.0, t_max=1.0, evaluate=lambda t: (t, math.nan))], 0.5, "k has no point at θ"),
        ([arc(0.5, 2.0, False)], 0.25, "the arc runs from angle 0.5 to 2"),
    ],
)
def test_where_the_curve_has_no_point(inputs: List[Any], parameter: float, reason: str) -> None:
    with pytest.raises(ValueError, match=reason.replace("(", r"\(")):
        place_on_curve(inputs, parameter)


def test_a_quarter_turn_is_exact() -> None:
    circle = curve("Circle", center=SimpleNamespace(x=0.0, y=0.0), radius=5.0)
    assert place_on_curve([circle], math.pi / 2) == (0.0, 5.0)
    assert place_on_curve([circle], math.pi) == (-5.0, 0.0)
