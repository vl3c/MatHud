"""Regression tests for numeric robustness of shape helpers in MathUtils."""

from __future__ import annotations

import math
import unittest

from drawables.position import Position
from utils.geometry.ellipses import get_ellipse_formula
from utils.geometry.points import is_right_angle
from utils.geometry.polygons import circumcenter, is_rectangle
from utils.geometry.segments import is_point_on_segment
from utils.math_utils import MathUtils


class TestEllipseFormula(unittest.TestCase):
    @staticmethod
    def _evaluate_lhs(formula: str, x: float, y: float) -> float:
        lhs, rhs = formula.split("=")
        return float(eval(lhs, {"__builtins__": {}}, {"x": x, "y": y})) - float(rhs)

    def _assert_points_satisfy(self, cx: float, cy: float, rx: float, ry: float, rotation: float) -> None:
        formula = get_ellipse_formula(cx, cy, rx, ry, rotation)
        rot = math.radians(rotation)
        for k in range(12):
            t = k * math.pi / 6
            lx, ly = rx * math.cos(t), ry * math.sin(t)
            x = cx + lx * math.cos(rot) - ly * math.sin(rot)
            y = cy + lx * math.sin(rot) + ly * math.cos(rot)
            self.assertAlmostEqual(self._evaluate_lhs(formula, x, y), 0.0, places=6, msg=formula)

    def test_rotated_formula_uses_center_x_in_cross_term(self) -> None:
        self._assert_points_satisfy(5, -3, 3, 2, 30)

    def test_rotated_formula_keeps_precision_for_large_radii(self) -> None:
        formula = get_ellipse_formula(0, 0, 300, 200, 30)
        self.assertNotIn("0.0*", formula)
        self.assertNotIn("e-", formula)
        self._assert_points_satisfy(0, 0, 300, 200, 30)
        self._assert_points_satisfy(-120.5, 40.25, 300, 200, 75)

    def test_rotated_formula_negative_cross_term(self) -> None:
        formula = get_ellipse_formula(1, 2, 3, 2, 30)
        self.assertIn(" - ", formula)
        self._assert_points_satisfy(1, 2, 3, 2, 30)
        self._assert_points_satisfy(1, 2, 3, 2, 120)


class TestIsRectangleScale(unittest.TestCase):
    @staticmethod
    def _rotated_rectangle(cx: float, cy: float, w: float, h: float, angle: float) -> list[float]:
        ux, uy = math.cos(angle), math.sin(angle)
        vx, vy = -uy, ux
        coords: list[float] = []
        for i, j in ((0, 0), (1, 0), (1, 1), (0, 1)):
            coords.extend([cx + i * w * ux + j * h * vx, cy + i * w * uy + j * h * vy])
        return coords

    def test_rotated_rectangles_accepted_at_large_scale(self) -> None:
        for scale in (1.0, 200.0, 1000.0, 1e5):
            for k in range(12):
                angle = 0.1 + k * 0.5
                coords = self._rotated_rectangle(scale * 0.3, -scale * 0.7, scale, scale * 0.61, angle)
                self.assertTrue(is_rectangle(*coords), f"scale={scale} angle={angle}")

    def test_rotated_squares_accepted_at_large_scale(self) -> None:
        for scale in (200.0, 1000.0):
            coords = self._rotated_rectangle(17.0, 3.0, scale, scale, 0.7)
            self.assertTrue(is_rectangle(*coords))

    def test_non_rectangles_rejected_at_large_scale(self) -> None:
        # Parallelogram with a 1e-4 rad skew
        self.assertFalse(is_rectangle(0, 0, 1000, 0, 1000.1, 1000, 0.1, 1000))
        # Kite-like quadrilateral
        self.assertFalse(is_rectangle(0, 0, 1000, 0, 1000, 1000, 0, 1001))

    def test_is_right_angle_scale_invariant(self) -> None:
        self.assertTrue(is_right_angle(Position(0, 0), Position(3000.3, 0), Position(0, 4000.7)))
        self.assertFalse(is_right_angle(Position(0, 0), Position(1e-3, 0), Position(1e-6, 1e-3)))


class TestPointOnSegmentTolerance(unittest.TestCase):
    def test_tiny_segment_rejects_point_far_relative_to_length(self) -> None:
        # Point is ~7e-5 away from a segment only ~1.4e-3 long
        self.assertFalse(is_point_on_segment(0.0005, 0.0006, 0.0, 0.0, 0.001, 0.001))
        self.assertTrue(is_point_on_segment(0.0005, 0.0005, 0.0, 0.0, 0.001, 0.001))

    def test_huge_segment_accepts_point_close_relative_to_length(self) -> None:
        self.assertTrue(is_point_on_segment(500000.0, 500000.5, 0.0, 0.0, 1e6, 1e6))
        self.assertFalse(is_point_on_segment(500000.0, 500100.0, 0.0, 0.0, 1e6, 1e6))


class TestCircumcenterPrecision(unittest.TestCase):
    def test_far_from_origin(self) -> None:
        ox, oy = 1e6 + 0.123, -2e6 + 0.456
        cx, cy, r = circumcenter(ox, oy, ox + 3.7, oy + 0.3, ox + 0.2, oy + 4.1)
        rcx, rcy, rr = circumcenter(0, 0, 3.7, 0.3, 0.2, 4.1)
        self.assertAlmostEqual(cx - ox, rcx, places=6)
        self.assertAlmostEqual(cy - oy, rcy, places=6)
        self.assertAlmostEqual(r, rr, places=6)

    def test_tiny_triangle_is_not_collinear(self) -> None:
        cx, cy, r = circumcenter(0, 0, 1e-5, 0, 0, 1e-5)
        self.assertAlmostEqual(cx / 1e-5, 0.5, places=9)
        self.assertAlmostEqual(cy / 1e-5, 0.5, places=9)
        self.assertAlmostEqual(r / 1e-5, math.sqrt(2) / 2, places=9)

    def test_collinear_points_still_rejected(self) -> None:
        with self.assertRaises(ValueError):
            circumcenter(1e6, 1e6, 1e6 + 1, 1e6 + 1, 1e6 + 2, 1e6 + 2)
        with self.assertRaises(ValueError):
            circumcenter(0, 0, 1e-5, 0, 2e-5, 0)
        with self.assertRaises(ValueError):
            circumcenter(1, 1, 1, 1, 2, 3)


class TestNumericalDerivativeScale(unittest.TestCase):
    def test_derivative_at_large_x(self) -> None:
        for x in (1e5, 1e8, 1e10):
            deriv = MathUtils.numerical_derivative_at(lambda v: v * v, x)
            self.assertIsNotNone(deriv)
            self.assertAlmostEqual(deriv / (2 * x), 1.0, places=5)

    def test_derivative_near_zero_unchanged(self) -> None:
        deriv = MathUtils.numerical_derivative_at(math.sin, 0.0)
        self.assertAlmostEqual(deriv, 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
