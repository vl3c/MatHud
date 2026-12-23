"""Pure Python tests for corners, jumps and cusps (static/client/utils/calculus/local_shape.py).

The Brython suite (client_tests/test_tangent_manager.py) covers what the tangent and normal
tools do with the answer.
"""

from __future__ import annotations

import math
import unittest
from typing import Callable, Tuple

from server_tests import python_path_setup  # noqa: F401
from utils.calculus.local_shape import (
    CORNER,
    CUSP,
    JUMP,
    SMOOTH,
    LocalShape,
    graph_shape,
    local_shape,
    turns_where_velocity_vanishes,
)

Real = Callable[[float], float]


def _curve_shape(x: Real, y: Real, t: float) -> LocalShape:
    return local_shape(lambda value: (x(value), y(value)), t)


def _polar_shape(r: Real, theta: float) -> LocalShape:
    return _curve_shape(lambda t: r(t) * math.cos(t), lambda t: r(t) * math.sin(t), theta)


def _signed_square(value: float) -> float:
    return value * abs(value)


class TestGraphs(unittest.TestCase):
    def assertKind(self, kind: str, f: Real, x: float) -> LocalShape:
        shape = graph_shape(f, x)
        self.assertEqual(shape.kind, kind, f"at x={x}")
        return shape

    def test_corners(self) -> None:
        self.assertKind(CORNER, abs, 0)
        self.assertKind(CORNER, lambda x: abs(x * x - 4), -2)
        self.assertKind(CORNER, lambda x: max(x, x * x), 1)
        self.assertKind(CORNER, lambda x: math.sqrt(1 - math.cos(x)), 0)
        self.assertKind(CORNER, lambda x: math.asin(math.sin(x)), math.pi / 2)
        self.assertKind(CORNER, lambda x: abs(x) + 1e9, 0)
        self.assertKind(CORNER, lambda x: 1e5 * abs(x - 2), 2)
        self.assertKind(CORNER, lambda x: 1e7 * abs(x), 0)
        self.assertKind(CORNER, lambda x: 0.001 * abs(x) + x * x, 0)
        self.assertKind(CORNER, lambda x: abs(math.sin(x)), 3000 * math.pi)

    def test_corner_gives_the_direction_of_each_side(self) -> None:
        shape = self.assertKind(CORNER, lambda x: abs(x) + x, 0)
        assert shape.before is not None and shape.after is not None
        self.assertAlmostEqual(shape.before[1] / shape.before[0], 0.0)
        self.assertAlmostEqual(shape.after[1] / shape.after[0], 2.0)

    def test_corner_at_a_rounded_x(self) -> None:
        """pi and 1/3 written with eight digits are close enough to the corner to spoil the slope."""
        self.assertKind(CORNER, lambda x: abs(math.sin(x)), 3.1415927)
        self.assertKind(CORNER, lambda x: abs(3 * x - 1), 0.33333333)
        for offset in (2e-8, 7e-8, 1e-7):
            self.assertKind(CORNER, lambda x: 20 * abs(x), offset)

    def test_beside_a_corner_is_smooth(self) -> None:
        self.assertKind(SMOOTH, abs, 1e-3)
        self.assertKind(SMOOTH, lambda x: abs(math.sin(x)), 3.14159)

    def test_smooth_graphs(self) -> None:
        cases: Tuple[Tuple[Real, float], ...] = (
            (lambda x: x * x, 0),
            (lambda x: 5.0, 0),
            (_signed_square, 0),
            (lambda x: abs(x) ** 1.5, 0),
            (lambda x: abs(x) ** 1.1, 0),
            (lambda x: 1e8 * x * x, 0),
            (lambda x: math.sqrt(x * x + 1e-12), 0),
            (lambda x: math.sin(1000 * x), 0.3),
            (lambda x: math.cos(x) + 1e6, 0),
            (lambda x: 1 / x, 1e-6),
            (math.tan, 1.5707),
            (lambda x: x**10, 10),
            (math.exp, 20),
            (lambda x: 1 / math.sin(x), 1e5),
        )
        for index, (f, x) in enumerate(cases):
            with self.subTest(case=index):
                self.assertKind(SMOOTH, f, x)

    def test_bend_that_changes_sign_beside_x_is_smooth(self) -> None:
        self.assertKind(SMOOTH, _signed_square, 1e-7)
        self.assertKind(SMOOTH, lambda x: _signed_square(math.sin(x)), 3.1415927)
        self.assertKind(SMOOTH, lambda x: _signed_square(x - 1 / 3), 0.33333333)

    def test_vertical_tangent_is_smooth(self) -> None:
        for root in (3, 5, 7):
            self.assertKind(SMOOTH, lambda x: math.copysign(abs(x) ** (1 / root), x), 0)

    def test_cusps_have_a_vertical_tangent(self) -> None:
        for power in (1 / 3, 1 / 2, 2 / 3, 0.9):
            shape = self.assertKind(CUSP, lambda x: abs(x) ** power, 0)
            assert shape.cusp_direction is not None
            self.assertAlmostEqual(abs(shape.cusp_direction[1]), 1.0)

    def test_jumps(self) -> None:
        self.assertKind(JUMP, math.floor, 1)
        self.assertKind(JUMP, lambda x: x - math.floor(x), 3)
        self.assertKind(JUMP, lambda x: float((x > 0) - (x < 0)), 0)
        self.assertKind(JUMP, lambda x: math.floor(3 * x), 0.33333334)
        self.assertKind(SMOOTH, math.floor, 1.5)

    def test_edge_of_the_domain_has_nothing_to_compare(self) -> None:
        self.assertKind(SMOOTH, math.sqrt, 0)
        self.assertKind(SMOOTH, lambda x: math.nan if x < 0 else abs(x), 0)


class TestCurves(unittest.TestCase):
    def assertKind(self, kind: str, x: Real, y: Real, t: float) -> None:
        self.assertEqual(_curve_shape(x, y, t).kind, kind)

    def assertCusp(self, shape: LocalShape, degrees: float) -> None:
        """The curve turns back along a line at this angle (0 to 180 degrees)."""
        self.assertEqual(shape.kind, CUSP)
        assert shape.cusp_direction is not None
        ux, uy = shape.cusp_direction
        angle = math.radians(degrees)
        self.assertAlmostEqual(ux * math.sin(angle) - uy * math.cos(angle), 0.0, places=5)

    def test_corner_and_jump(self) -> None:
        self.assertKind(CORNER, abs, lambda t: t, 0)
        self.assertKind(CORNER, lambda t: 1e-10 * t, lambda t: 1e-10 * abs(t), 0)
        self.assertKind(JUMP, math.floor, lambda t: t, 1)

    def test_a_change_of_speed_alone_is_no_corner(self) -> None:
        self.assertKind(SMOOTH, lambda t: abs(t) + 2 * t, lambda t: abs(t) + 2 * t, 0)
        self.assertKind(SMOOTH, lambda t: abs(t) + 2 * t, lambda t: (abs(t) + 2 * t) ** 2, 0)

    def test_polar_corners(self) -> None:
        self.assertEqual(_polar_shape(lambda t: 1 + abs(math.sin(t)), 0).kind, CORNER)
        square = _polar_shape(lambda t: 1 / max(abs(math.cos(t)), abs(math.sin(t))), math.pi / 4)
        self.assertEqual(square.kind, CORNER)

    def test_turning_back_at_the_pole_is_a_cusp(self) -> None:
        """r = abs(...) passes the pole along one line, although its velocity changes at once."""
        self.assertCusp(_polar_shape(lambda t: abs(math.sin(t)), 0), 0)
        self.assertCusp(_polar_shape(lambda t: abs(math.sin(t)), math.pi), 0)
        self.assertCusp(_polar_shape(lambda t: abs(math.cos(2 * t)), math.pi / 4), 45)
        self.assertCusp(_polar_shape(lambda t: 2 * abs(math.cos(t)), 1.5707963), 90)
        self.assertCusp(_polar_shape(lambda t: abs(1 + 2 * math.cos(t)), 2 * math.pi / 3), 120)

    def test_retracing_a_curve_is_a_cusp(self) -> None:
        for t in (math.pi, 3.1415927):
            self.assertCusp(_curve_shape(math.cos, lambda s: abs(math.sin(s)), t), 90)

    def test_stopping_at_a_point_is_no_jump(self) -> None:
        """sin(π) is 1.2e-16, so max(0, sin(θ)) ends a rounding error away from the pole."""
        self.assertEqual(_polar_shape(lambda t: max(0.0, math.sin(t)), math.pi).kind, SMOOTH)
        self.assertEqual(_polar_shape(lambda t: math.sqrt(max(0.0, math.sin(t))), math.pi).kind, SMOOTH)
        lemniscate = _polar_shape(lambda t: math.sqrt(max(0.0, math.cos(2 * t))), math.pi / 4)
        self.assertEqual(lemniscate.kind, SMOOTH)

    def test_corner_where_the_velocity_vanishes(self) -> None:
        def square(t: float) -> Tuple[float, float]:
            return _signed_square(math.cos(t)), _signed_square(math.sin(t))

        for corner in (0, math.pi / 2, math.pi, 2 * math.pi):
            self.assertEqual(local_shape(square, corner).kind, SMOOTH)
            self.assertTrue(turns_where_velocity_vanishes(square, corner))
        self.assertTrue(turns_where_velocity_vanishes(lambda t: (t**3, abs(t) ** 3), 0))
        self.assertFalse(turns_where_velocity_vanishes(lambda t: (t**3, 2 * t**3), 0))
        self.assertFalse(turns_where_velocity_vanishes(lambda t: (t**3, t**4), 0))
        self.assertFalse(turns_where_velocity_vanishes(lambda t: (t**2, t**3), 0))
        self.assertFalse(turns_where_velocity_vanishes(lambda t: (3.0, 4.0), 0))


if __name__ == "__main__":
    unittest.main()
