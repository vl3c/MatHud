"""The formulas of the constructions (static/client/utils/geometry/constructions.py)."""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Sequence

import pytest

from server_tests import client_renderer  # noqa: F401  # a browser stub, and static/client on the path

from utils.geometry.constructions import (
    CONSTRUCTIONS,
    Vec,
    compute_construction,
    same_places,
)


def random_points(seed: int, count: int) -> List[Vec]:
    """Points of a figure of any size, near the origin or far from it, with no two directions alike."""
    chooser = random.Random(seed)
    size, away = chooser.choice([0.01, 1, 10, 1e4]), chooser.choice([0, 0, 100])
    while True:
        points = [(away + chooser.uniform(-size, size), away + chooser.uniform(-size, size)) for _ in range(count)]
        if count < 3 or abs(cross(points[0], points[1], points[2])) > 0.05 * size * size:
            return points


def cross(a: Vec, b: Vec, c: Vec) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def distance_to_line(point: Sequence[float], a: Vec, b: Vec) -> float:
    return abs(cross(a, b, (point[0], point[1]))) / distance(a, b)


@pytest.mark.parametrize("seed", range(40))
class TestWhatTheOutputsAre:
    """Each construction has the property that defines it, on random figures."""

    def test_midpoint(self, seed: int) -> None:
        a, b = random_points(seed, 2)
        [middle] = compute_construction("midpoint", [a, b], {})
        assert distance(middle, a) == pytest.approx(distance(a, b) / 2)
        assert distance(middle, b) == pytest.approx(distance(a, b) / 2)

    def test_perpendicular_bisector(self, seed: int) -> None:
        a, b = random_points(seed, 2)
        ends = compute_construction("perpendicular_bisector", [a, b], {"length": 4})
        assert distance(*ends) == pytest.approx(4)
        for end in ends:
            assert distance(end, a) == pytest.approx(distance(end, b))

    def test_perpendicular_foot(self, seed: int) -> None:
        point, a, b = random_points(seed, 3)
        [foot] = compute_construction("perpendicular_foot", [point, a, b], {})
        assert distance_to_line(foot, a, b) == pytest.approx(0, abs=1e-9 * distance(a, b) + 1e-12)
        assert distance(foot, point) == pytest.approx(distance_to_line(point, a, b))

    @pytest.mark.parametrize("reflex", [False, True])
    def test_angle_bisector(self, seed: int, reflex: bool) -> None:
        vertex, arm1, arm2 = random_points(seed, 3)
        [end] = compute_construction("angle_bisector", [vertex, arm1, arm2], {"length": 3, "reflex": reflex})
        assert distance(end, vertex) == pytest.approx(3)
        assert distance_to_line(end, vertex, arm1) == pytest.approx(distance_to_line(end, vertex, arm2))
        toward = [
            (end[0] - vertex[0]) * (p[0] - vertex[0]) + (end[1] - vertex[1]) * (p[1] - vertex[1]) for p in (arm1, arm2)
        ]
        assert (sum(t / distance(vertex, p) for t, p in zip(toward, (arm1, arm2))) < 0) == reflex

    def test_parallel_line(self, seed: int) -> None:
        through, a, b = random_points(seed, 3)
        start, end = compute_construction("parallel_line", [through, a, b], {})
        assert distance(start, end) == pytest.approx(6)
        assert distance(((start[0] + end[0]) / 2, (start[1] + end[1]) / 2), through) == pytest.approx(0, abs=1e-9)
        along = (end[0] - start[0]) * (b[1] - a[1]) - (end[1] - start[1]) * (b[0] - a[0])
        assert along == pytest.approx(0, abs=1e-9 * distance(a, b) * 6)

    def test_circumcircle(self, seed: int) -> None:
        points = random_points(seed, 3)
        center, (radius,) = compute_construction("circumcircle", points, {})
        for point in points:
            assert distance(center, point) == pytest.approx(radius, rel=1e-6)

    def test_incircle(self, seed: int) -> None:
        a, b, c = random_points(seed, 3)
        center, (radius,) = compute_construction("incircle", [a, b, c], {})
        for side in ((a, b), (b, c), (c, a)):
            assert distance_to_line(center, *side) == pytest.approx(radius, rel=1e-6)
        turns = {cross(*side, (center[0], center[1])) > 0 for side in ((a, b), (b, c), (c, a))}
        assert len(turns) == 1, "the centre is not inside"

    @pytest.mark.parametrize("op", sorted(op for op, rule in CONSTRUCTIONS.items() if rule.inputs))
    def test_order_of_interchangeable_inputs_does_not_matter(self, seed: int, op: str) -> None:
        """Up to which end of a line comes first."""
        rule = CONSTRUCTIONS[op]
        points = random_points(seed, rule.inputs)
        swapped = list(points)
        for group in rule.interchangeable:
            swapped[group[0]], swapped[group[1]] = swapped[group[1]], swapped[group[0]]
        first, second = compute_construction(op, points, {}), compute_construction(op, swapped, {})
        if rule.outputs == ("Point", "Point"):
            first, second = sorted(first), sorted(second)
        assert same_places(first, second, 1e-7 * max(abs(v) for values in first for v in values))


class TestWhereThereIsNone:
    @pytest.mark.parametrize(
        "op, points, reason",
        [
            ("perpendicular_bisector", [(1, 1), (1, 1)], "same place"),
            ("perpendicular_foot", [(0, 0), (1, 1), (1, 1)], "same place"),
            ("parallel_line", [(0, 0), (1, 1), (1, 1)], "same place"),
            ("angle_bisector", [(0, 0), (0, 0), (1, 1)], "zero length"),
            ("circumcircle", [(0, 0), (1, 1), (2, 2)], "on one line"),
            ("circumcircle", [(0, 0), (0, 0), (2, 1)], "on one line"),
            ("incircle", [(0, 0), (3, 0), (1, 0)], "on one line"),
        ],
    )
    def test_the_reason_is_given(self, op: str, points: List[Vec], reason: str) -> None:
        with pytest.raises(ValueError, match=reason):
            compute_construction(op, points, {})

    def test_degenerate_input_with_a_result(self) -> None:
        assert compute_construction("midpoint", [(1, 1), (1, 1)], {}) == [(1, 1)]
        assert compute_construction("perpendicular_foot", [(3, 0), (0, 0), (1, 0)], {}) == [(3, 0)]

    def test_straight_angle(self) -> None:
        line: List[Vec] = [(0, 0), (2, 0), (-3, 0)]
        [end] = compute_construction("angle_bisector", line, {"length": 2})
        assert end == pytest.approx((0, 2))
        [end] = compute_construction("angle_bisector", line, {"length": 2, "mirrored": True})
        assert end == pytest.approx((0, -2))


@pytest.mark.parametrize("op", ["perpendicular_bisector", "parallel_line", "angle_bisector"])
@pytest.mark.parametrize("params", [{"length": 2.5}, {"length": 9.0, "mirrored": True}])
def test_refit_finds_the_parameters_of_moved_outputs(op: str, params: Dict[str, Any]) -> None:
    rule = CONSTRUCTIONS[op]
    points: List[Vec] = [(1, 2), (4, 2), (-7, 2)][: rule.inputs]
    moved = compute_construction(op, points, params)
    assert rule.refit is not None
    found = [candidate for candidate in rule.refit(points, moved, {"length": 6.0})]
    assert any(same_places(compute_construction(op, points, candidate), moved, 1e-9) for candidate in found)
