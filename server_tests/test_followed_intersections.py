"""Which intersection a followed point is (static/client/utils/geometry/followed_intersections.py)."""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

import pytest

from server_tests import client_renderer  # noqa: F401  # lets the drawables load without a browser

from drawables.circle import Circle
from drawables.ellipse import Ellipse
from drawables.function import Function
from drawables.point import Point
from drawables.quadrilateral import Quadrilateral
from drawables.segment import Segment
from drawables.triangle import Triangle
from utils.geometry.constructions import CONSTRUCTIONS, compute_construction
from utils.geometry.followed_intersections import (
    are_two_figures,
    crossings_now,
    intersection_identity,
    intersection_place,
    mirrored_identity,
    walk_now,
)
from utils.geometry.intersections.walks import Crossing, Walk
from utils.geometry.tangents import parameter_of_contact, tangent_at
from utils.geometry.intersections_that_stay import Others, is_doubled, the_touch
from utils.geometry.tracked_intersections import (
    Track,
    matched,
    moved_a_little,
    seen_from_line,
    tracks_of,
    unmarked_taken,
)

X_AXIS: List[Any] = [(-10.0, 0.0), (10.0, 0.0)]


def circle(x: float, y: float, radius: float) -> Circle:
    return Circle(Point(x, y, "C"), radius)


def polygon(*corners: Tuple[float, float]) -> Any:
    points = [Point(x, y, f"P{index}") for index, (x, y) in enumerate(corners)]
    sides = [Segment(point, points[(index + 1) % len(points)]) for index, point in enumerate(points)]
    return Triangle(*sides) if len(corners) == 3 else Quadrilateral(*sides)


triangle = polygon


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


def crossings(inputs: List[Any], params: Optional[Dict[str, Any]] = None) -> Tuple[Walk, List[Crossing]]:
    walk = walk_now(inputs, params or {})
    return walk, crossings_now(inputs, params or {}, walk)


def graph(expression: str, left: float = -9, right: float = 9) -> Function:
    return Function(expression, "f", left_bound=left, right_bound=right)


def placed(inputs: List[Any]) -> List[Track]:
    """Every intersection with a point on it, labelled from left to right."""
    return [track.labelled(label) for label, track in enumerate(tracks_of(crossings(inputs)[1]))]


def moved(tracks: List[Track], inputs: List[Any]) -> List[Track]:
    walk, found = crossings(inputs)
    return matched(tracks, found, walk)


def shown(tracks: List[Track]) -> Dict[int, float]:
    return {track.label: round(track.x, 3) for track in tracks if track.label is not None and track.alive}


class TestCrossings:
    def test_neighbours_cross_in_opposite_ways(self) -> None:
        walk, found = crossings([graph("x^3 - 4*x"), *X_AXIS])
        assert [round(crossing.x, 6) for crossing in found] == [-2, 0, 2]
        signs = [crossing.sign for crossing in found]
        assert signs in ([1, -1, 1], [-1, 1, -1])

    def test_a_touch_counts_double(self) -> None:
        found = crossings([graph("x^2"), *X_AXIS])[1]
        assert [crossing.x for crossing in found] == [0, 0]
        assert sorted(crossing.sign for crossing in found) == [-1, 1]

    @pytest.mark.parametrize(
        "inputs, count",
        [
            ([Ellipse(Point(0, 0, "C"), 5, 2), circle(0, 0, 3)], 4),
            ([*X_AXIS, triangle((-3, -2), (5, -2), (0, 4))], 2),
            ([circle(0, 0, 3), triangle((-3, -2), (5, -2), (0, 4))], 6),
            ([triangle((-3, 0), (5, 0), (0, 6)), triangle((-3, 4), (5, 4), (0, -3))], 6),
            ([graph("x^2 - 3"), triangle((-3, 0), (5, 0), (0, 6))], 4),
        ],
    )
    def test_round_closed_figures_the_ways_alternate(self, inputs: List[Any], count: int) -> None:
        signs = [crossing.sign for crossing in crossings(inputs)[1]]
        assert len(signs) == count
        assert all(first == -second for first, second in zip(signs, [*signs[1:], signs[0]]))

    def test_a_function_without_bounds_needs_a_range(self) -> None:
        inputs = [Function("x^2 - 4", "f"), *X_AXIS]
        assert [crossing.x for crossing in crossings(inputs, {"x_range": [0, 5]})[1]] == pytest.approx([2])
        with pytest.raises(ValueError, match="no range"):
            crossings(inputs)


class TestMatching:
    def test_a_pair_that_vanishes_leaves_the_others_alone(self) -> None:
        line = lambda height: [(-9.0, height), (9.0, height)]  # noqa: E731
        first = placed([graph("x*sin(x)"), *line(1.5)])
        assert len(first) == 6
        gone = moved(first, [graph("x*sin(x)"), *line(2.0)])
        assert shown(gone) == {0: -6.591, 5: 6.591}
        back = moved(gone, [graph("x*sin(x)"), *line(1.5)])
        assert shown(back) == shown(first)

    def test_a_wave_that_slides_takes_its_points_along(self) -> None:
        axis = [(-9.0, 0.5), (9.0, 0.5)]
        tracks = placed([graph("sin(x)"), *axis])
        start = shown(tracks)
        for step in range(1, 11):
            tracks = moved(tracks, [graph(f"sin(x - {step / 10})"), *axis])
        for label, x in shown(tracks).items():
            assert x == pytest.approx(start[label] + 1, abs=2e-3)

    def test_no_two_points_on_one_place(self) -> None:
        cubic = "x^3"
        tracks = placed([graph("2*sin(x)"), graph(cubic)])
        for moved_cubic in ("x^3 + 1", "(x - 1)^3 + 1"):
            tracks = moved(tracks, [graph("2*sin(x)"), graph(moved_cubic)])
            places = list(shown(tracks).values())
            assert len(places) == len(set(places))
        assert len(places) == 3

    def test_of_a_touching_pair_the_point_goes_on(self) -> None:
        tracks = [
            track.labelled(0 if index == 0 else None) for index, track in enumerate(placed([graph("x^2"), *X_AXIS]))
        ]
        assert shown(moved(tracks, [graph("x - 5"), *X_AXIS])) == {0: 5}
        assert shown(moved(tracks, [graph("5 - x"), *X_AXIS])) == {0: 5}

    def test_one_that_leaves_over_an_end_comes_back(self) -> None:
        def curve(height: float) -> List[Any]:
            return [graph("x"), (0.0, height), (3.0, height)]

        tracks = placed(curve(2))
        tracks = moved(tracks, curve(4))
        assert shown(tracks) == {}
        assert shown(moved(tracks, curve(1))) == {0: 1}

    def test_from_one_side_of_a_polygon_to_the_next(self) -> None:
        line = [(-5.0, -1.0), (5.0, 3.0)]
        tracks = placed([polygon((-2, -2), (2, -2), (2, 2), (-2, 2)), *line])
        assert shown(tracks) == {0: -2, 1: 2}
        assert shown(moved(tracks, [polygon((-2, -3), (2, -3), (2, 1), (-2, 1)), *line])) == {0: -2, 1: 0}

    @pytest.mark.parametrize("angle", range(0, 360, 30))
    def test_closed_figures_meet_again_where_they_met(self, angle: int) -> None:
        def ellipse(distance: float) -> List[Any]:
            turn = math.radians(angle)
            center = Point(distance * math.cos(turn), distance * math.sin(turn), "C")
            return [Ellipse(center, 5, 2, rotation_angle=angle), circle(0, 0, 3)]

        start = placed(ellipse(4))
        apart = moved(moved(start, ellipse(6)), ellipse(20))
        assert shown(apart) == {}
        assert shown(moved(apart, ellipse(4))) == shown(start)

    def test_a_circle_that_passes_through_keeps_its_points(self) -> None:
        def figures(x: float) -> List[Any]:
            return [Ellipse(Point(0, 0, "C"), 4, 2), circle(x, 0, 3)]

        tracks = placed(figures(-5))
        for x in (-4, -3, -2, -1, 0, 1, 2, 3, 4, 5):
            tracks = unmarked_taken(moved(tracks, figures(x)), walk_now(figures(x), {}))
            assert sorted(shown(tracks)) == [0, 1]
        assert set(shown(tracks).values()) == {round(crossing.x, 3) for crossing in crossings(figures(5))[1]}

    @pytest.mark.parametrize(
        "before, after, places",
        [
            ("x^2 - 4", "4 - x^2", {0: -2, 1: 2}),
            ("sin(x)", "-sin(x)", {0: -6.283, 1: -3.142, 2: 0, 3: 3.142, 4: 6.283}),
            ("(x + 1)*(x - 2)", "4 - x - x^2", {0: -2.562, 1: 1.562}),
            ("x^2 - 4", "0*x + 1", {}),
        ],
    )
    def test_a_graph_turned_upside_down(self, before: str, after: str, places: Dict[int, float]) -> None:
        assert shown(moved(placed([graph(before), *X_AXIS]), [graph(after), *X_AXIS])) == places

    def test_after_a_large_jump_none_is_lost(self) -> None:
        curve = lambda height: [graph("x^3 - 3*x"), (-9.0, height), (9.0, height)]  # noqa: E731
        tracks = start = placed(curve(0.0))
        assert shown(moved(tracks, curve(3.0))) == {2: 2.104}
        for height in (3.0, -3.0, 0.0):
            tracks = moved(tracks, curve(height))
        assert shown(tracks) == shown(start)

    def test_a_wave_stretched_keeps_its_points(self) -> None:
        """Two new intersections come up near them, between the wave and the hyperbola."""
        start = placed([graph("3*sin(x)", 0, 30), graph("4/(x - 1)", 1.5, 30)])
        stretched = shown(moved(start, [graph("3*sin(0.8*x)", 0, 30), graph("4/(x - 1)", 1.5, 30)]))
        assert [stretched[label] for label in (0, 1)] == [8.09, 11.624]

    def test_a_segment_turned_back_to_front(self) -> None:
        start = placed([graph("x^2 - 3"), (-5.0, 0.0), (5.0, 1.0)])
        turned = [graph("x^2 - 3"), (5.0, 1.0), (-5.0, 0.0)]
        seen, is_sure = seen_from_line(start, (1.0, 0.1), (-1.0, -0.1))
        assert is_sure
        assert shown(moved(seen, turned)) == shown(start)
        assert not seen_from_line(start, (1.0, 0.0), (0.0, 1.0))[1]

    @pytest.mark.parametrize("seed", range(20))
    def test_small_steps_agree_with_the_search(self, seed: int) -> None:
        chooser = random.Random(seed)
        curve = chooser.choice(["sin(x - {a})", "x*sin(x) - {a}", "x^2/3 - {a}", "3*cos(x) - {a}"])
        other = chooser.choice([[*X_AXIS], [circle(1, 0, 4)], [Ellipse(Point(0, 0, "C"), 5, 3)]])
        quick = slow = placed([graph(curve.format(a=0.5)), *other])
        for step in range(1, 40):
            inputs = [graph(curve.format(a=0.5 + step / 20)), *other]
            walk = walk_now(inputs, {})
            slow = moved(slow, inputs)
            stepped = moved_a_little(quick, walk)
            quick = moved(quick, inputs) if stepped is None else stepped
            assert shown(quick) == pytest.approx(shown(slow), abs=2e-3)


class TestIdentity:
    def test_the_rank_from_left_to_right(self) -> None:
        inputs = [graph("x^3 - 4*x"), *X_AXIS]
        for rank, x in enumerate((-2, 0, 2)):
            assert intersection_identity(inputs, {}, (x, 0)) == {"which": rank}
        assert intersection_identity(inputs, {}, (1, 0)) is None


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
            (["Triangle", "Point", "Point"], True),
            (["Triangle", "GenericPolygon"], True),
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


class TestOthers:
    """Matching the intersections besides the ones that stay."""

    def match(self, before: str, after: str, line: str, staying: float) -> Dict[int, float]:
        tracks = placed([graph(before), graph(line)])
        walk, found = crossings([graph(after), graph(line)])
        pair = [[round(place.x, 6) for place in places].index(staying) for places in (tracks, found)]
        others = Others(tracks, found, [(pair[0], pair[1])], walk)
        result = others.with_stayed(matched(others.tracks, others.crossings, walk))
        assert [track.sign for track in result if track.alive] == [crossing.sign for crossing in found]
        assert [track.s for track in result] == sorted(track.s for track in result)
        return shown(result)

    def test_one_passes_over_the_one_that_stays(self) -> None:
        assert self.match("x*(x - 2)", "x*(x + 1)", "0", 0) == {0: 0, 1: -1}

    def test_the_ones_around_it_vanish_together(self) -> None:
        assert self.match("x^3 - 4*x", "x^3 + x", "0", 0) == {1: 0}

    def test_two_pass_over_it(self) -> None:
        assert self.match("(x + 2)*(x + 1)*x", "x*(x - 1)*(x - 2)", "0", 0) == {0: 1, 1: 2, 2: 0}

    def test_one_place_where_they_touch(self) -> None:
        touching = tracks_of(crossings([graph("x^3"), graph("3*x - 2")])[1])
        assert the_touch(touching) == 1
        assert is_doubled(touching, 1) and not is_doubled(touching, 0)
        assert the_touch(tracks_of(crossings([graph("sin(x)"), graph("1")])[1])) is None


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
