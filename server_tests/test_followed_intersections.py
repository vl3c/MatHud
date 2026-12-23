"""Which intersection a followed point is (static/client/utils/geometry/followed_intersections.py)."""

from __future__ import annotations

import itertools
import math
import random
from typing import Any, List, Optional, Sequence, Tuple

import pytest

from server_tests import client_renderer  # noqa: F401  # lets the drawables load without a browser

from drawables.circle import Circle
from drawables.ellipse import Ellipse
from drawables.function import Function
from drawables.point import Point
from utils.geometry.constructions import CONSTRUCTIONS, compute_construction
from utils.geometry.followed_intersections import (
    _shared_in_order,
    are_two_figures,
    intersection_identity,
    intersection_place,
    mirrored_identity,
)
from utils.geometry.tangents import parameter_of_contact, tangent_at

Place = Tuple[float, float]
X_AXIS: List[Any] = [(-10.0, 0.0), (10.0, 0.0)]


def circle(x: float, y: float, radius: float) -> Circle:
    return Circle(Point(x, y, "C"), radius)


def total(last_places: Sequence[Place], places: Sequence[Place], order: Sequence[Optional[int]]) -> float:
    return sum(math.dist(last, places[index]) for last, index in zip(last_places, order) if index is not None)


class TestSharingOut:
    @pytest.mark.parametrize("seed", range(60))
    def test_least_movement_in_order(self, seed: int) -> None:
        chooser = random.Random(seed)
        count, places_count = chooser.randint(1, 5), chooser.randint(1, 6)
        last_places = sorted((chooser.uniform(-5, 5), chooser.uniform(-1, 1)) for _ in range(count))
        places = sorted((chooser.uniform(-5, 5), chooser.uniform(-1, 1)) for _ in range(places_count))
        order = _shared_in_order(last_places, places)
        used = [index for index in order if index is not None]
        assert len(used) == min(count, places_count)
        assert used == sorted(set(used))
        possible = []
        if count <= places_count:
            possible = [list(some) for some in itertools.combinations(range(places_count), count)]
        else:
            for kept in itertools.combinations(range(count), places_count):
                possible.append([kept.index(i) if i in kept else None for i in range(count)])
        assert total(last_places, places, order) == pytest.approx(
            min(total(last_places, places, option) for option in possible)
        )


class TestLinesAndCircles:
    def test_the_side_is_kept_through_a_tangency(self) -> None:
        for height in (0.0, 1.0, 1.9999, 2.0, 1.5):
            half = math.sqrt(4 - height * height)
            for which, side in ((0, -1), (1, 1)):
                x, y = intersection_place([*X_AXIS, circle(3, height, 2)], {"which": which})
                assert (x, y) == pytest.approx((3 + side * half, 0), abs=1e-6)

    @pytest.mark.parametrize("seed", range(40))
    def test_a_constructed_tangent_goes_on_touching(self, seed: int) -> None:
        """Rounding errors in the ends of a tangent do not part it from its circle."""
        chooser = random.Random(seed)
        around = circle(chooser.uniform(-50, 50), chooser.uniform(-50, 50), chooser.uniform(0.1, 20))
        ends = compute_construction("tangent_line", [around], {"parameter": chooser.uniform(0, 6.28), "length": 3})
        x, y = intersection_place([*ends, around], {"which": 0})
        assert (x, y) == pytest.approx(((ends[0][0] + ends[1][0]) / 2, (ends[0][1] + ends[1][1]) / 2), abs=1e-3)

    @pytest.mark.parametrize("inner", [False, True])
    def test_touching_circles(self, inner: bool) -> None:
        third = 1 / 3
        second = circle(third - 1, 0.7, third) if inner else circle(1 + third, 0.7, third)
        x, y = intersection_place([circle(0, 0.7, 1), second], {"which": 1})
        assert (x, y) == pytest.approx((-1 if inner else 1, 0.7), abs=1e-6)

    @pytest.mark.parametrize(
        "inputs, reason",
        [
            ([(0, 0), (4, 0), (0, 1), (4, 1)], "parallel"),
            ([(0, 0), (4, 0), (5, -1), (5, 1)], "beyond the end of a segment"),
            ([(0, 0), (0, 0), (5, -1), (5, 1)], "no size"),
            ([*X_AXIS, circle(0, 5, 2)], "do not meet"),
            ([circle(0, 0, 1), circle(0, 0, 2)], "do not meet"),
        ],
    )
    def test_the_reason_is_given(self, inputs: List[Any], reason: str) -> None:
        with pytest.raises(ValueError, match=reason):
            compute_construction("intersection", inputs, {})

    def test_a_reflection_turns_two_circles_round(self) -> None:
        above = intersection_place([circle(0, 0, 5), circle(6, 0, 5)], {"which": 0})
        assert above == pytest.approx((3, 4))
        flipped = mirrored_identity({"which": 0})
        assert intersection_place([circle(0, 0, 5), circle(-6, 0, 5)], flipped) == pytest.approx((-3, 4))


class TestFunctions:
    def test_the_rank_is_found_and_kept(self) -> None:
        inputs = [Function("x^3 - 4*x", "f", left_bound=-9, right_bound=9), *X_AXIS]
        for rank, x in enumerate((-2, 0, 2)):
            identity = intersection_identity(inputs, {}, (x, 0))
            assert identity == {"which": rank, "of": 3}
        moved = [Function("(x-5)^3 - 4*(x-5)", "f", left_bound=-9, right_bound=9), *X_AXIS]
        assert intersection_place(moved, {"which": 1, "of": 3}) == pytest.approx((5, 0))

    def test_no_point_there(self) -> None:
        inputs = [Function("x^2 - 4", "f", left_bound=-9, right_bound=9), *X_AXIS]
        assert intersection_identity(inputs, {}, (1, 0)) is None

    def test_with_one_place_for_two_points_the_nearer_has_it(self) -> None:
        inputs = [Function("x^2 - 4", "f", left_bound=0, right_bound=9), *X_AXIS]
        params = {"of": 2, "placed_together": [(0, (-2.0, 0.0)), (1, (2.0, 0.0))]}
        assert intersection_place(inputs, {**params, "which": 1}) == pytest.approx((2, 0))
        with pytest.raises(ValueError, match="fewer points"):
            intersection_place(inputs, {**params, "which": 0, "hidden": True})

    def test_a_function_without_bounds_needs_a_range(self) -> None:
        inputs = [Function("x^2 - 4", "f"), *X_AXIS]
        assert intersection_place(inputs, {"which": 1, "of": 2, "x_range": [-5, 5]}) == pytest.approx((2, 0))
        with pytest.raises(ValueError, match="no range"):
            intersection_place(inputs, {"which": 1, "of": 2})

    def test_nearby_agrees_with_the_search(self) -> None:
        last = (1.9, 0.0)
        for shift in (0.0, 0.01, -0.2):
            inputs = [Function(f"x^2 - 4 + {shift}", "f", left_bound=-9, right_bound=9), *X_AXIS]
            params = {"which": 1, "of": 2, "placed_together": [(0, (-1.9, 0.0)), (1, last)]}
            quick = intersection_place(inputs, {**params, "nearby": True})
            assert quick == pytest.approx(intersection_place(inputs, params), abs=1e-9)


class TestEllipses:
    def test_points_share_the_places_by_distance(self) -> None:
        inputs = [Ellipse(Point(0, 0, "C"), 5, 2), circle(0, 0, 3)]
        corners = [(-2.4397501823713, 1.7457431218879), (2.4397501823713, 1.7457431218879)]
        together = [(0, (corners[1][0] + 0.1, 1.7)), (1, (corners[0][0], 1.8))]
        for which, corner in ((0, corners[1]), (1, corners[0])):
            place = intersection_place(inputs, {"which": which, "of": 4, "placed_together": together})
            assert place == pytest.approx(corner)


class TestInputs:
    @pytest.mark.parametrize(
        "names, fits",
        [
            (["Point", "Point", "Point", "Point"], True),
            (["Circle", "Point", "Point"], True),
            (["Function", "PiecewiseFunction"], True),
            (["Point", "Circle"], False),
            (["Point", "Point", "Point", "Circle"], False),
            (["Circle"], False),
            (["Circle", "PolarFunction"], False),
        ],
    )
    def test_two_objects(self, names: List[str], fits: bool) -> None:
        assert are_two_figures(names) == fits
        assert CONSTRUCTIONS["intersection"].fits(names) == fits

    def test_a_tangent_takes_one_curve(self) -> None:
        assert CONSTRUCTIONS["tangent_line"].fits(["Ellipse"])
        assert not CONSTRUCTIONS["tangent_line"].fits(["Point"])
        assert not CONSTRUCTIONS["tangent_line"].fits(["Circle", "Circle"])
        assert CONSTRUCTIONS["midpoint"].fits(["Point", "Point"])


class TestTangents:
    @pytest.mark.parametrize("rotation", [0, 25, -70])
    def test_the_direction_turns_steadily_round_an_ellipse(self, rotation: float) -> None:
        curve = Ellipse(Point(1, 2, "C"), 5, 2, rotation_angle=rotation)
        before = tangent_at(curve, 0)[1]
        for step in range(1, 201):
            contact, direction = tangent_at(curve, step * math.tau / 200)
            assert before[0] * direction[0] + before[1] * direction[1] > 0.9
            found = parameter_of_contact(curve, contact)
            assert found is not None
            assert math.cos(found - step * math.tau / 200) == pytest.approx(1)
            before = direction

    @pytest.mark.parametrize("op", ["tangent_line", "normal_line"])
    @pytest.mark.parametrize("mirrored", [False, True])
    def test_a_moved_one_is_recognised(self, op: str, mirrored: bool) -> None:
        curve = circle(1, 1, 3)
        moved = compute_construction(op, [curve], {"parameter": 2.5, "length": 7, "mirrored": mirrored})
        refit = CONSTRUCTIONS[op].refit
        assert refit is not None
        [params] = refit([curve], moved, {"parameter": 1.0, "length": 4})
        assert compute_construction(op, [curve], params)[0] == pytest.approx(moved[0])
