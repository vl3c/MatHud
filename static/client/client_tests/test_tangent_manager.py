"""Tests for TangentManager - tangent and normal line creation."""

from __future__ import annotations

import math
import unittest
from typing import List, Optional

from view.canvas import Canvas
from drawables.segment import Segment
from utils.geometry.circles import circle_tangent_slope_at_angle
from utils.geometry.ellipses import ellipse_tangent_slope_at_angle
from utils.calculus.derivatives import numerical_derivative_at


class TestTangentManager(unittest.TestCase):
    """Test suite for TangentManager functionality."""

    def setUp(self) -> None:
        """Set up test canvas with draw disabled."""
        self.canvas = Canvas(500, 500, draw_enabled=False)

    def _get_segment_names(self) -> List[str]:
        """Get names of all segments on canvas."""
        return [d.name for d in self.canvas.get_drawables_by_class_name("Segment")]

    def _get_segment_by_name(self, name: str) -> Optional[Segment]:
        """Get a segment by name."""
        return self.canvas.drawable_manager.segment_manager.get_segment_by_name(name)


class TestTangentToFunction(TestTangentManager):
    """Tests for tangent lines to functions y=f(x)."""

    def test_tangent_to_parabola_at_origin(self) -> None:
        """Tangent to y=x^2 at x=0 should be horizontal (slope=0)."""
        self.canvas.draw_function("x^2", "f1")
        segment = self.canvas.drawable_manager.tangent_manager.create_tangent_line("f1", 0)

        # Tangent at x=0 has slope 0 (y'=2x, y'(0)=0)
        # Point is (0, 0)
        # Segment should be horizontal with y=0 for both endpoints
        self.assertAlmostEqual(segment.point1.y, 0.0, places=5)
        self.assertAlmostEqual(segment.point2.y, 0.0, places=5)

    def test_tangent_to_parabola_at_x_equals_1(self) -> None:
        """Tangent to y=x^2 at x=1 should have slope 2."""
        self.canvas.draw_function("x^2", "f1")
        segment = self.canvas.drawable_manager.tangent_manager.create_tangent_line("f1", 1, length=2.0)

        # Tangent at x=1 has slope 2 (y'=2x, y'(1)=2)
        # Point is (1, 1)
        # Calculate expected slope from segment endpoints
        dx = segment.point2.x - segment.point1.x
        dy = segment.point2.y - segment.point1.y
        if abs(dx) > 1e-10:
            actual_slope = dy / dx
            self.assertAlmostEqual(actual_slope, 2.0, places=3)

    def test_tangent_to_sine_at_origin(self) -> None:
        """Tangent to y=sin(x) at x=0 should have slope 1."""
        self.canvas.draw_function("sin(x)", "f1")
        segment = self.canvas.drawable_manager.tangent_manager.create_tangent_line("f1", 0)

        # y' = cos(x), y'(0) = 1
        # Point is (0, 0)
        dx = segment.point2.x - segment.point1.x
        dy = segment.point2.y - segment.point1.y
        if abs(dx) > 1e-10:
            actual_slope = dy / dx
            self.assertAlmostEqual(actual_slope, 1.0, places=3)

    def test_tangent_with_custom_length(self) -> None:
        """Test that custom length is respected."""
        self.canvas.draw_function("x", "f1")
        segment = self.canvas.drawable_manager.tangent_manager.create_tangent_line("f1", 0, length=10.0)

        # Calculate actual length
        dx = segment.point2.x - segment.point1.x
        dy = segment.point2.y - segment.point1.y
        actual_length = math.sqrt(dx**2 + dy**2)
        self.assertAlmostEqual(actual_length, 10.0, places=3)

    def test_tangent_with_custom_color(self) -> None:
        """Test that custom color is applied."""
        self.canvas.draw_function("x", "f1")
        segment = self.canvas.drawable_manager.tangent_manager.create_tangent_line("f1", 0, color="red")
        self.assertEqual(segment.color, "red")

    def test_tangent_inherits_curve_color(self) -> None:
        """Test that tangent inherits curve color by default."""
        self.canvas.draw_function("x", "f1", color="blue")
        segment = self.canvas.drawable_manager.tangent_manager.create_tangent_line("f1", 0)
        self.assertEqual(segment.color, "blue")

    def test_tangent_to_nonexistent_curve_raises(self) -> None:
        """Test that error is raised for nonexistent curve."""
        with self.assertRaises(ValueError):
            self.canvas.drawable_manager.tangent_manager.create_tangent_line("nonexistent", 0)


class TestNormalToFunction(TestTangentManager):
    """Tests for normal lines to functions y=f(x)."""

    def test_normal_to_parabola_at_origin(self) -> None:
        """Normal to y=x^2 at x=0 should be vertical."""
        self.canvas.draw_function("x^2", "f1")
        segment = self.canvas.drawable_manager.tangent_manager.create_normal_line("f1", 0)

        # Tangent at x=0 is horizontal (slope=0)
        # Normal should be vertical (both points have same x)
        self.assertAlmostEqual(segment.point1.x, segment.point2.x, places=5)

    def test_normal_to_parabola_at_x_equals_1(self) -> None:
        """Normal to y=x^2 at x=1 should have slope -0.5."""
        self.canvas.draw_function("x^2", "f1")
        segment = self.canvas.drawable_manager.tangent_manager.create_normal_line("f1", 1, length=2.0)

        # Tangent slope = 2, so normal slope = -1/2
        dx = segment.point2.x - segment.point1.x
        dy = segment.point2.y - segment.point1.y
        if abs(dx) > 1e-10:
            actual_slope = dy / dx
            self.assertAlmostEqual(actual_slope, -0.5, places=3)

    def test_normal_perpendicular_to_tangent(self) -> None:
        """Test that normal is perpendicular to tangent."""
        self.canvas.draw_function("x^3", "f1")

        tangent = self.canvas.drawable_manager.tangent_manager.create_tangent_line("f1", 1, length=4.0)
        normal = self.canvas.drawable_manager.tangent_manager.create_normal_line("f1", 1, length=4.0)

        # Calculate slopes
        t_dx = tangent.point2.x - tangent.point1.x
        t_dy = tangent.point2.y - tangent.point1.y
        n_dx = normal.point2.x - normal.point1.x
        n_dy = normal.point2.y - normal.point1.y

        # Dot product of perpendicular vectors should be ~0
        dot_product = t_dx * n_dx + t_dy * n_dy
        self.assertAlmostEqual(dot_product, 0.0, places=3)


class TestTangentToCircle(TestTangentManager):
    """Tests for tangent lines to circles."""

    def test_tangent_to_circle_at_angle_0(self) -> None:
        """Tangent to circle at angle 0 (rightmost point) should be vertical."""
        circle = self.canvas.create_circle(0, 0, 3)
        segment = self.canvas.drawable_manager.tangent_manager.create_tangent_line(circle.name, 0)

        # At angle 0, point is (3, 0), tangent is vertical
        self.assertAlmostEqual(segment.point1.x, segment.point2.x, places=5)
        self.assertAlmostEqual(segment.point1.x, 3.0, places=5)

    def test_tangent_to_circle_at_angle_pi_over_2(self) -> None:
        """Tangent to circle at angle pi/2 (top) should be horizontal."""
        circle = self.canvas.create_circle(0, 0, 3)
        segment = self.canvas.drawable_manager.tangent_manager.create_tangent_line(circle.name, math.pi / 2)

        # At angle pi/2, point is (0, 3), tangent is horizontal
        self.assertAlmostEqual(segment.point1.y, segment.point2.y, places=5)
        self.assertAlmostEqual(segment.point1.y, 3.0, places=5)

    def test_normal_to_circle_passes_through_center(self) -> None:
        """Normal to circle should pass through center."""
        cx, cy = 2.0, 3.0
        circle = self.canvas.create_circle(cx, cy, 5)
        segment = self.canvas.drawable_manager.tangent_manager.create_normal_line(circle.name, math.pi / 4, length=10.0)

        # Check that the line (extended) passes through center
        # Using the line equation: (y - y1) / (y2 - y1) = (x - x1) / (x2 - x1)
        x1, y1 = segment.point1.x, segment.point1.y
        x2, y2 = segment.point2.x, segment.point2.y

        # Calculate parameter t for center point
        if abs(x2 - x1) > 1e-10:
            t = (cx - x1) / (x2 - x1)
            expected_y = y1 + t * (y2 - y1)
            self.assertAlmostEqual(expected_y, cy, places=3)
        else:
            # Vertical line case
            self.assertAlmostEqual(x1, cx, places=3)


class TestTangentToEllipse(TestTangentManager):
    """Tests for tangent lines to ellipses."""

    def test_tangent_to_ellipse_at_angle_0(self) -> None:
        """Tangent to ellipse at angle 0 should be vertical."""
        ellipse = self.canvas.create_ellipse(0, 0, 4, 2, 0)
        segment = self.canvas.drawable_manager.tangent_manager.create_tangent_line(ellipse.name, 0)

        # At angle 0, point is (4, 0), tangent is vertical
        self.assertAlmostEqual(segment.point1.x, segment.point2.x, places=5)
        self.assertAlmostEqual(segment.point1.x, 4.0, places=5)

    def test_tangent_to_ellipse_at_angle_pi_over_2(self) -> None:
        """Tangent to ellipse at angle pi/2 should be horizontal."""
        ellipse = self.canvas.create_ellipse(0, 0, 4, 2, 0)
        segment = self.canvas.drawable_manager.tangent_manager.create_tangent_line(ellipse.name, math.pi / 2)

        # At angle pi/2, point is (0, 2), tangent is horizontal
        self.assertAlmostEqual(segment.point1.y, segment.point2.y, places=5)
        self.assertAlmostEqual(segment.point1.y, 2.0, places=5)


class TestTangentToParametricFunction(TestTangentManager):
    """Tests for tangent lines to parametric functions."""

    def test_tangent_to_parametric_circle_at_t_0(self) -> None:
        """Tangent to parametric circle at t=0 should be vertical."""
        self.canvas.draw_parametric_function("cos(t)", "sin(t)", "p1")
        segment = self.canvas.drawable_manager.tangent_manager.create_tangent_line("p1", 0)

        # At t=0: x=cos(0)=1, y=sin(0)=0
        # dx/dt=-sin(t), dy/dt=cos(t)
        # At t=0: dx/dt=0, dy/dt=1 -> vertical tangent
        self.assertAlmostEqual(segment.point1.x, segment.point2.x, places=5)
        self.assertAlmostEqual(segment.point1.x, 1.0, places=5)

    def test_tangent_to_parametric_circle_at_t_pi_over_2(self) -> None:
        """Tangent to parametric circle at t=pi/2 should be horizontal."""
        self.canvas.draw_parametric_function("cos(t)", "sin(t)", "p1")
        segment = self.canvas.drawable_manager.tangent_manager.create_tangent_line("p1", math.pi / 2)

        # At t=pi/2: x=0, y=1
        # dx/dt=-1, dy/dt=0 -> horizontal tangent
        self.assertAlmostEqual(segment.point1.y, segment.point2.y, places=5)
        self.assertAlmostEqual(segment.point1.y, 1.0, places=5)

    def test_tangent_to_linear_parametric(self) -> None:
        """Tangent to linear parametric curve t, 2*t should have slope 2."""
        self.canvas.draw_parametric_function("t", "2*t", "p1", t_min=0, t_max=10)
        segment = self.canvas.drawable_manager.tangent_manager.create_tangent_line("p1", 5)

        # dx/dt=1, dy/dt=2, slope=2
        dx = segment.point2.x - segment.point1.x
        dy = segment.point2.y - segment.point1.y
        if abs(dx) > 1e-10:
            actual_slope = dy / dx
            self.assertAlmostEqual(actual_slope, 2.0, places=3)

    def _direction(self, segment: object) -> tuple:
        dx = segment.point2.x - segment.point1.x  # type: ignore[attr-defined]
        dy = segment.point2.y - segment.point1.y  # type: ignore[attr-defined]
        length = math.hypot(dx, dy)
        return dx / length, dy / length

    def test_tangent_where_velocity_vanishes_follows_the_limit_direction(self) -> None:
        """(t^3, 2t^3) at t=0 has both derivatives zero, but its tangent has slope 2."""
        self.canvas.draw_parametric_function("t^3", "2*t^3", "p1", t_min=-1, t_max=1)
        ux, uy = self._direction(self.canvas.drawable_manager.tangent_manager.create_tangent_line("p1", 0))
        self.assertAlmostEqual(uy / ux, 2.0, places=3)

    def test_tangent_at_a_cusp_is_horizontal(self) -> None:
        """(t^2, t^3) has a cusp at t=0 whose tangent is the x-axis."""
        self.canvas.draw_parametric_function("t^2", "t^3", "p1", t_min=-1, t_max=1)
        ux, uy = self._direction(self.canvas.drawable_manager.tangent_manager.create_tangent_line("p1", 0))
        self.assertAlmostEqual(abs(ux), 1.0, places=4)
        normal_ux, normal_uy = self._direction(self.canvas.drawable_manager.tangent_manager.create_normal_line("p1", 0))
        self.assertAlmostEqual(abs(normal_uy), 1.0, places=4)

    def test_tangent_of_a_tiny_curve_keeps_its_slope(self) -> None:
        """(1e-10 t, 1e-10 t) moves slowly, but its tangent still has slope 1."""
        self.canvas.draw_parametric_function("1e-10*t", "1e-10*t", "p1", t_min=-1, t_max=1)
        ux, uy = self._direction(self.canvas.drawable_manager.tangent_manager.create_tangent_line("p1", 0))
        self.assertAlmostEqual(uy / ux, 1.0, places=6)

    def test_zero_length_raises(self) -> None:
        self.canvas.draw_parametric_function("t", "2*t", "p1", t_min=0, t_max=10)
        with self.assertRaises(ValueError):
            self.canvas.drawable_manager.tangent_manager.create_tangent_line("p1", 1, length=0)
        with self.assertRaises(ValueError):
            self.canvas.drawable_manager.tangent_manager.create_normal_line("p1", 1, length=0)


class TestTangentAtCornersAndJumps(TestTangentManager):
    """A corner or a jump has no tangent: both tools refuse it and leave the canvas as it was."""

    def _refusal(self, name: str, parameter: float) -> str:
        """The message both tools refuse with, after checking they created nothing."""
        manager = self.canvas.drawable_manager.tangent_manager
        undo_steps = len(self.canvas.undo_redo_manager.undo_stack)
        messages = []
        for create in (manager.create_tangent_line, manager.create_normal_line):
            with self.assertRaises(ValueError) as context:
                create(name, parameter)
            messages.append(str(context.exception))
        self.assertEqual(messages[0], messages[1])
        self.assertEqual(self._get_segment_names(), [])
        self.assertEqual(len(self.canvas.undo_redo_manager.undo_stack), undo_steps)
        return messages[0]

    def test_corner_of_abs(self) -> None:
        self.canvas.draw_function("abs(x)", "f1")
        self.assertEqual(
            self._refusal("f1", 0),
            "Function 'f1' has a corner at x=0 (slope -1 before it, 1 after it); there is no tangent or normal there",
        )

    def test_other_corners_of_functions(self) -> None:
        self.canvas.draw_function("abs(x^2 - 4)", "f1")
        self.assertIn("corner", self._refusal("f1", 2))
        self.canvas.draw_function("max(x, x^2)", "f2")
        self.assertIn("slope 1 before it, 2 after it", self._refusal("f2", 1))
        self.canvas.draw_function("abs(sin(x))", "f3")
        self.assertIn("corner", self._refusal("f3", math.pi))

    def test_jump_of_a_function(self) -> None:
        self.canvas.draw_function("floor(x)", "f1")
        self.assertIn("breaks at x=1", self._refusal("f1", 1))

    def test_corners_of_parametric_and_polar_curves(self) -> None:
        self.canvas.draw_parametric_function("t", "abs(t)", "p1", t_min=-1, t_max=1)
        self.assertIn("corner at t=0", self._refusal("p1", 0))
        self.canvas.draw_parametric_function("cos(t)*abs(cos(t))", "sin(t)*abs(sin(t))", "p2")
        for t in (0, math.pi / 2, math.pi, 2 * math.pi):
            self.assertIn("corner", self._refusal("p2", t))
        self.canvas.drawable_manager.polar_function_manager.draw_polar_function("1 + abs(sin(theta))", name="r1")
        self.assertIn("corner at θ=0", self._refusal("r1", 0))

    def test_beside_a_corner_the_tangent_follows_its_side(self) -> None:
        self.canvas.draw_function("abs(x)", "f1")
        segment = self.canvas.drawable_manager.tangent_manager.create_tangent_line("f1", -0.001)
        slope = (segment.point2.y - segment.point1.y) / (segment.point2.x - segment.point1.x)
        self.assertAlmostEqual(slope, -1.0, places=6)

    def test_polar_curve_that_turns_back_at_the_pole_has_a_tangent(self) -> None:
        manager = self.canvas.drawable_manager.tangent_manager
        for expression, theta, slope in (
            ("abs(sin(theta))", 0, 0.0),
            ("abs(cos(2*theta))", math.pi / 4, 1.0),
            ("max(0, sin(theta))", math.pi, 0.0),
            ("sqrt(max(0, cos(2*theta)))", math.pi / 4, 1.0),
        ):
            curve = self.canvas.drawable_manager.polar_function_manager.draw_polar_function(expression)
            segment = manager.create_tangent_line(curve.name, theta)
            drawn = (segment.point2.y - segment.point1.y) / (segment.point2.x - segment.point1.x)
            self.assertAlmostEqual(drawn, slope, places=5, msg=expression)

    def test_astroid_cusps_keep_their_tangent(self) -> None:
        self.canvas.draw_parametric_function("cos(t)^3", "sin(t)^3", "p1")
        manager = self.canvas.drawable_manager.tangent_manager
        level = manager.create_tangent_line("p1", math.pi)
        self.assertAlmostEqual(level.point1.y, level.point2.y, places=3)
        upright = manager.create_tangent_line("p1", math.pi / 2)
        self.assertAlmostEqual(upright.point1.x, upright.point2.x, places=3)

    def test_cusp_of_a_function_has_a_vertical_tangent(self) -> None:
        self.canvas.draw_function("sqrt(abs(x))", "f1")
        manager = self.canvas.drawable_manager.tangent_manager
        tangent = manager.create_tangent_line("f1", 0)
        self.assertAlmostEqual(tangent.point1.x, tangent.point2.x, places=6)
        normal = manager.create_normal_line("f1", 0)
        self.assertAlmostEqual(normal.point1.y, normal.point2.y, places=6)


class TestTangentFunctions(unittest.TestCase):
    """Tests for the tangent slope and derivative functions."""

    def test_numerical_derivative_at_polynomial(self) -> None:
        """Test numerical derivative of x^2 at x=3."""

        # y = x^2, y' = 2x, y'(3) = 6
        def func(x):
            return x**2

        deriv = numerical_derivative_at(func, 3.0)
        self.assertIsNotNone(deriv)
        self.assertAlmostEqual(deriv, 6.0, places=4)

    def test_numerical_derivative_at_trig(self) -> None:
        """Test numerical derivative of sin(x) at x=0."""
        # y = sin(x), y' = cos(x), y'(0) = 1
        deriv = numerical_derivative_at(math.sin, 0.0)
        self.assertIsNotNone(deriv)
        self.assertAlmostEqual(deriv, 1.0, places=4)

    def test_circle_tangent_at_angle_0(self) -> None:
        """Circle tangent at angle 0 should be vertical."""
        point, slope = circle_tangent_slope_at_angle(0, 0, 1, 0)
        self.assertAlmostEqual(point[0], 1.0, places=5)
        self.assertAlmostEqual(point[1], 0.0, places=5)
        self.assertIsNone(slope)  # Vertical

    def test_circle_tangent_at_angle_pi_over_2(self) -> None:
        """Circle tangent at angle pi/2 should be horizontal."""
        point, slope = circle_tangent_slope_at_angle(0, 0, 1, math.pi / 2)
        self.assertAlmostEqual(point[0], 0.0, places=5)
        self.assertAlmostEqual(point[1], 1.0, places=5)
        self.assertAlmostEqual(slope, 0.0, places=5)  # Horizontal

    def test_ellipse_tangent_at_angle_0(self) -> None:
        """Ellipse tangent at angle 0 should be vertical."""
        point, slope = ellipse_tangent_slope_at_angle(0, 0, 2, 1, 0)
        self.assertAlmostEqual(point[0], 2.0, places=5)
        self.assertAlmostEqual(point[1], 0.0, places=5)
        self.assertIsNone(slope)  # Vertical


class TestUndoRedo(TestTangentManager):
    """Tests for undo/redo support."""

    def test_tangent_line_undo(self) -> None:
        """Test that creating a tangent line can be undone."""
        self.canvas.draw_function("x^2", "f1")
        initial_count = len(self._get_segment_names())

        self.canvas.drawable_manager.tangent_manager.create_tangent_line("f1", 1)
        self.assertEqual(len(self._get_segment_names()), initial_count + 1)

        self.canvas.undo()
        self.assertEqual(len(self._get_segment_names()), initial_count)

    def test_normal_line_undo(self) -> None:
        """Test that creating a normal line can be undone."""
        self.canvas.draw_function("x^2", "f1")
        initial_count = len(self._get_segment_names())

        self.canvas.drawable_manager.tangent_manager.create_normal_line("f1", 1)
        self.assertEqual(len(self._get_segment_names()), initial_count + 1)

        self.canvas.undo()
        self.assertEqual(len(self._get_segment_names()), initial_count)

    def test_tangent_line_redo(self) -> None:
        """Test that undo can be redone."""
        self.canvas.draw_function("x^2", "f1")
        initial_count = len(self._get_segment_names())

        self.canvas.drawable_manager.tangent_manager.create_tangent_line("f1", 1)
        self.canvas.undo()
        self.canvas.redo()

        self.assertEqual(len(self._get_segment_names()), initial_count + 1)
