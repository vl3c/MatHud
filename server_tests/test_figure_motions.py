"""The motion that takes a whole figure along (static/client/utils/geometry/figure_motions.py)."""

from __future__ import annotations

import cmath
import math
from typing import Any, List

import pytest

from server_tests import client_renderer  # noqa: F401  # lets the drawables load without a browser

from drawables.circle import Circle
from drawables.ellipse import Ellipse
from drawables.function import Function
from drawables.point import Point
from utils.geometry.figure_motions import Motion, motion_between, pose_of

SEGMENT = ((1.0, 2.0), (4.0, 3.0))


def figure(motion: Motion) -> List[Any]:
    """An ellipse and a circle, taken along by the motion."""
    size = abs(motion.turn)
    turned = math.degrees(cmath.phase(motion.turn))
    ellipse = Ellipse(
        Point(*motion.moved(1, 0), "C"), 4 * size, 2 * size, rotation_angle=turned + (-30 if motion.reflects else 30)
    )
    return [ellipse, Circle(Point(*motion.moved(2, 3), "D"), 3 * size)]


@pytest.mark.parametrize(
    "motion",
    [
        Motion(1, 0),
        Motion(1, 10 - 4j),
        Motion(cmath.rect(1, 2.0), 1j),
        Motion(-1, 3),
        Motion(2.5, -1),
        Motion(1, 0, reflects=True),
        Motion(cmath.rect(1, -1.0), 2, reflects=True),
    ],
)
def test_the_motion_is_found(motion: Motion) -> None:
    before, after = ([pose_of(value) for value in figure(place)] for place in (Motion(1, 0), motion))
    found = motion_between(before, after)
    assert found is not None
    assert found.moved(5, 1) == pytest.approx(motion.moved(5, 1))
    assert found.is_none() == motion.is_none()


def test_no_motion_when_only_one_of_them_moved() -> None:
    still, moved = figure(Motion(1, 0)), figure(Motion(1, 2))
    for after in ([still[0], moved[1]], [moved[0], still[1]], [Circle(Point(0, 0, "E"), 1), still[1]]):
        assert motion_between([pose_of(value) for value in still], [pose_of(value) for value in after]) is None


def test_a_graph_drawn_anew_did_not_move() -> None:
    graph = Function("x", "f")
    before = [pose_of(graph), pose_of(SEGMENT)]
    assert motion_between(before, [pose_of(graph), pose_of(SEGMENT)]) is not None
    graph.redefine("-x", None, None, None)
    assert motion_between(before, [pose_of(graph), pose_of(SEGMENT)]) is None


def test_graphs_are_shifted() -> None:
    graph = Function("x^2", "f")
    before = [pose_of(graph), pose_of(SEGMENT)]
    graph.translate(3, 0)
    graph.translate(0, -1)
    shifted = tuple((x + 3, y - 1) for x, y in SEGMENT)
    found = motion_between(before, [pose_of(graph), pose_of(shifted)])
    assert found is not None and found.moved(0, 0) == (3, -1)
    assert motion_between(before, [pose_of(graph), pose_of(SEGMENT)]) is None
    turned_back = (shifted[1], shifted[0])
    assert motion_between(before, [pose_of(graph), pose_of(turned_back)]) is None
