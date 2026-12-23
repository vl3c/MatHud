"""Pure Python tests for intersections of canvas objects (utils.geometry.object_intersections).

The Brython suite (static/client/client_tests/test_object_intersections.py) covers the
find_intersections tool on the canvas.
"""

from __future__ import annotations

import math
import random
import time
import unittest
from typing import Any, Dict, List, Tuple

from utils.calculus.function_features.find_features import scan_roots
from utils.geometry.intersections.curve_hits import CURVE_PAIR_SAMPLING_NOTE
from utils.geometry.intersections.curve_shapes import FunctionShape, ParametricShape
from utils.geometry.intersections.make_shapes import circle_shape, ellipse_shape, line_shape, polygon_shape
from utils.geometry.intersections.shapes import CircleShape, EllipseShape, LineShape, PointShape
from utils.geometry.object_intersections import find_object_intersections


def _xy(report: Dict[str, Any]) -> List[Tuple[float, float]]:
    return [(p["x"], p["y"]) for p in report["points"]]


class _Assertions(unittest.TestCase):
    def assertPoints(self, report: Dict[str, Any], expected: List[Tuple[float, float]], tol: float = 1e-9) -> None:
        actual = _xy(report)
        self.assertEqual(len(actual), len(expected), actual)
        for (x, y), (ex, ey) in zip(actual, expected):
            self.assertAlmostEqual(x, ex, delta=tol * max(1.0, abs(ex)))
            self.assertAlmostEqual(y, ey, delta=tol * max(1.0, abs(ey)))


class TestLines(_Assertions):
    def test_crossing_segments_with_parameters(self) -> None:
        report = find_object_intersections(line_shape("s1", (0, 0), (2, 2)), line_shape("s2", (0, 2), (2, 0)))
        self.assertEqual(report["points"], [{"x": 1.0, "y": 1.0, "params": {"s1": {"t": 0.5}, "s2": {"t": 0.5}}}])
        self.assertEqual(report["total_found"], 1)
        self.assertEqual(report["overlaps"], [])

    def test_segments_that_miss_meet_when_extended(self) -> None:
        a, b = ((0, 0), (1, 1)), ((3, 0), (4, -1))
        self.assertEqual(find_object_intersections(line_shape("s1", *a), line_shape("s2", *b))["points"], [])
        report = find_object_intersections(line_shape("s1", *a, bounded=False), line_shape("s2", *b, bounded=False))
        self.assertEqual(report["points"], [{"x": 1.5, "y": 1.5, "params": {"s1": {"t": 1.5}, "s2": {"t": -1.5}}}])

    def test_a_segment_upright_but_for_rounding(self) -> None:
        """As a level one is after a rotation by 90 degrees."""
        report = find_object_intersections(
            line_shape("s1", (-4.3e-16, -7), (4.3e-16, 7)), FunctionShape("f", lambda x: x * x - 3, -10, 10)
        )
        self.assertPoints(report, [(0, -3)])

    def test_segment_end_on_the_other_segment(self) -> None:
        report = find_object_intersections(line_shape("s1", (0, 0), (2, 0)), line_shape("s2", (1, 0), (1, 5)))
        self.assertEqual(report["points"], [{"x": 1.0, "y": 0.0, "params": {"s1": {"t": 0.5}, "s2": {"t": 0.0}}}])

    def test_parallel_lines_have_a_note(self) -> None:
        report = find_object_intersections(line_shape("s1", (0, 0), (2, 0)), line_shape("s2", (0, 1), (3, 1)))
        self.assertEqual(report["points"], [])
        self.assertIn("parallel", report["notes"][0])

    def test_collinear_overlap_is_an_overlap_not_points(self) -> None:
        report = find_object_intersections(line_shape("s1", (0, 0), (2, 0)), line_shape("s2", (3, 0), (1, 0)))
        self.assertEqual(report["points"], [])
        self.assertEqual(report["overlaps"], [{"kind": "segment", "start": [1.0, 0.0], "end": [2.0, 0.0]}])

    def test_collinear_segments_touching_end_to_end_meet_in_one_point(self) -> None:
        report = find_object_intersections(line_shape("s1", (0, 0), (2, 0)), line_shape("s2", (2, 0), (3, 0)))
        self.assertEqual(report["points"], [{"x": 2.0, "y": 0.0, "params": {"s1": {"t": 1.0}, "s2": {"t": 0.0}}}])

    def test_collinear_apart_and_whole_lines(self) -> None:
        apart = find_object_intersections(line_shape("s1", (0, 0), (1, 1)), line_shape("s2", (2, 2), (3, 3)))
        self.assertEqual(apart["overlaps"], [])
        self.assertIn("one line", apart["notes"][0])
        lines = find_object_intersections(
            line_shape("s1", (0, 0), (1, 1), bounded=False), line_shape("s2", (2, 2), (3, 3), bounded=False)
        )
        self.assertEqual(lines["overlaps"], [{"kind": "line"}])

    def test_random_crossings_are_accurate(self) -> None:
        rng = random.Random(7)
        for _ in range(500):
            p = [(rng.uniform(-50, 50), rng.uniform(-50, 50)) for _ in range(4)]
            a, b = line_shape("a", p[0], p[1], False), line_shape("b", p[2], p[3], False)
            assert isinstance(a, LineShape) and isinstance(b, LineShape)
            for point in find_object_intersections(a, b)["points"]:
                scale = max(1.0, abs(point["x"]), abs(point["y"]))
                self.assertLess(abs(a.implicit(point["x"], point["y"])), 1e-9 * scale)
                self.assertLess(abs(b.implicit(point["x"], point["y"])), 1e-9 * scale)


class TestCircles(_Assertions):
    def test_segment_through_a_circle(self) -> None:
        report = find_object_intersections(line_shape("s", (-5, 0), (5, 0)), circle_shape("c", (0, 0), 3))
        self.assertEqual(
            report["points"],
            [
                {"x": -3.0, "y": 0.0, "params": {"s": {"t": 0.2}, "c": {"angle": 3.141592654}}},
                {"x": 3.0, "y": 0.0, "params": {"s": {"t": 0.8}, "c": {"angle": 0.0}}},
            ],
        )

    def test_segment_inside_a_circle_meets_it_only_when_extended(self) -> None:
        inside = find_object_intersections(line_shape("s", (0, 0), (1, 0)), circle_shape("c", (0, 0), 3))
        self.assertEqual(inside["points"], [])
        extended = find_object_intersections(line_shape("s", (0, 0), (1, 0), False), circle_shape("c", (0, 0), 3))
        self.assertPoints(extended, [(-3.0, 0.0), (3.0, 0.0)])
        self.assertEqual([p["params"]["s"]["t"] for p in extended["points"]], [-3.0, 3.0])

    def test_tangent_line_touches_once(self) -> None:
        report = find_object_intersections(line_shape("s", (-5, 3), (5, 3)), circle_shape("c", (0, 0), 3))
        self.assertEqual(len(report["points"]), 1)
        self.assertEqual(report["points"][0]["x"], 0.0)
        self.assertEqual(report["points"][0]["y"], 3.0)
        self.assertTrue(report["points"][0]["tangent"])

    def test_line_just_outside_misses(self) -> None:
        report = find_object_intersections(line_shape("s", (-5, 3.000001), (5, 3.000001)), circle_shape("c", (0, 0), 3))
        self.assertEqual(report["points"], [])

    def test_two_circles(self) -> None:
        report = find_object_intersections(circle_shape("c1", (0, 0), 5), circle_shape("c2", (6, 0), 5))
        self.assertPoints(report, [(3.0, -4.0), (3.0, 4.0)])
        self.assertNotIn("tangent", report["points"][0])

    def test_external_and_internal_tangency(self) -> None:
        outside = find_object_intersections(circle_shape("c1", (0, 0), 2), circle_shape("c2", (5, 0), 3))
        self.assertEqual(outside["points"][0]["x"], 2.0)
        self.assertTrue(outside["points"][0]["tangent"])
        inside = find_object_intersections(circle_shape("c1", (0, 0), 5), circle_shape("c2", (2, 0), 3))
        self.assertEqual(_xy(inside), [(5.0, 0.0)])
        self.assertTrue(inside["points"][0]["tangent"])
        smaller_first = find_object_intersections(circle_shape("c1", (2, 0), 3), circle_shape("c2", (0, 0), 5))
        self.assertEqual(_xy(smaller_first), [(5.0, 0.0)])

    def test_apart_nested_and_concentric_circles(self) -> None:
        self.assertEqual(
            find_object_intersections(circle_shape("a", (0, 0), 1), circle_shape("b", (5, 0), 1))["points"], []
        )
        self.assertEqual(
            find_object_intersections(circle_shape("a", (0, 0), 5), circle_shape("b", (1, 0), 1))["points"], []
        )
        concentric = find_object_intersections(circle_shape("a", (0, 0), 1), circle_shape("b", (0, 0), 2))
        self.assertIn("concentric", concentric["notes"][0])

    def test_identical_circles_overlap(self) -> None:
        report = find_object_intersections(circle_shape("c1", (1, 2), 5), circle_shape("c2", (1, 2), 5))
        self.assertEqual(report["points"], [])
        self.assertEqual(report["overlaps"], [{"kind": "circle"}])

    def test_random_circle_pairs_are_accurate(self) -> None:
        rng = random.Random(3)
        for _ in range(500):
            a = circle_shape("a", (rng.uniform(-5, 5), rng.uniform(-5, 5)), rng.uniform(0.5, 5))
            b = circle_shape("b", (rng.uniform(-5, 5), rng.uniform(-5, 5)), rng.uniform(0.5, 5))
            line = line_shape(
                "s", (rng.uniform(-9, 9), rng.uniform(-9, 9)), (rng.uniform(-9, 9), rng.uniform(-9, 9)), False
            )
            assert isinstance(a, CircleShape) and isinstance(b, CircleShape)
            for point in find_object_intersections(a, b)["points"] + find_object_intersections(line, a)["points"]:
                # Rounded to 10 significant digits
                self.assertLess(abs(a.implicit(point["x"], point["y"])), 1e-9 * a.scale())


class TestArcs(_Assertions):
    def test_arc_keeps_only_points_on_its_sweep(self) -> None:
        upper = circle_shape("a", (0, 0), 2, arc_start=0.0, arc_sweep=math.pi)
        crossing = find_object_intersections(upper, line_shape("s", (-3, 1), (3, 1)))
        self.assertPoints(crossing, [(-math.sqrt(3), 1.0), (math.sqrt(3), 1.0)])
        self.assertAlmostEqual(crossing["points"][0]["params"]["a"]["angle"], 5 * math.pi / 6, places=9)
        self.assertEqual(find_object_intersections(upper, line_shape("s", (-3, -1), (3, -1)))["points"], [])

    def test_arc_against_a_circle(self) -> None:
        left_half = circle_shape("a", (0, 0), 2, arc_start=math.pi / 2, arc_sweep=math.pi)
        self.assertEqual(find_object_intersections(left_half, circle_shape("c", (2, 0), 2))["points"], [])
        right_half = circle_shape("a", (0, 0), 2, arc_start=-math.pi / 2, arc_sweep=math.pi)
        self.assertPoints(
            find_object_intersections(right_half, circle_shape("c", (2, 0), 2)),
            [(1.0, -math.sqrt(3)), (1.0, math.sqrt(3))],
        )

    def test_arc_end_counts(self) -> None:
        quarter = circle_shape("a", (0, 0), 1, arc_start=0.0, arc_sweep=math.pi / 2)
        report = find_object_intersections(quarter, line_shape("s", (-2, 1), (2, 1)))
        self.assertEqual(_xy(report), [(0.0, 1.0)])
        self.assertTrue(report["points"][0]["tangent"])

    def test_arcs_of_one_circle_overlap(self) -> None:
        report = find_object_intersections(
            circle_shape("a1", (0, 0), 1, 0.0, math.pi), circle_shape("a2", (0, 0), 1, math.pi / 2, math.pi)
        )
        self.assertEqual(report["overlaps"], [{"kind": "arc", "start": [0.0, 1.0], "end": [-1.0, 0.0]}])
        self.assertEqual(report["points"], [])

    def test_arcs_sharing_only_an_end_meet_there(self) -> None:
        report = find_object_intersections(
            circle_shape("a1", (0, 0), 1, 0.0, math.pi / 2), circle_shape("a2", (0, 0), 1, math.pi / 2, math.pi / 2)
        )
        self.assertEqual(_xy(report), [(0.0, 1.0)])
        self.assertEqual(report["overlaps"], [])

    def test_arcs_can_overlap_in_two_pieces(self) -> None:
        report = find_object_intersections(
            circle_shape("a1", (0, 0), 1, 0.0, 3.0), circle_shape("a2", (0, 0), 1, 2.0, 5.5)
        )
        self.assertEqual(len(report["overlaps"]), 2)

    def test_circle_and_its_arc_overlap_along_the_arc(self) -> None:
        report = find_object_intersections(circle_shape("c", (0, 0), 1), circle_shape("a", (0, 0), 1, 1.0, 1.0))
        self.assertEqual(len(report["overlaps"]), 1)
        self.assertEqual(report["overlaps"][0]["kind"], "arc")


class TestEllipses(_Assertions):
    def test_line_through_a_rotated_ellipse(self) -> None:
        ellipse = ellipse_shape("e", (0, 0), 4, 2, math.radians(30))
        report = find_object_intersections(line_shape("s", (-5, 0), (5, 0)), ellipse)
        # On y = 0: x^2 (cos^2/16 + sin^2/4) = 1
        x = 1.0 / math.sqrt(math.cos(math.radians(30)) ** 2 / 16 + math.sin(math.radians(30)) ** 2 / 4)
        self.assertPoints(report, [(-x, 0.0), (x, 0.0)])

    def test_line_tangent_to_a_rotated_ellipse(self) -> None:
        # Radii 2 (x) and 4 (y) turned a quarter: the top of the ellipse is (0, 2)
        report = find_object_intersections(
            line_shape("s", (-10, 2), (10, 2)), ellipse_shape("e", (0, 0), 2, 4, math.pi / 2)
        )
        self.assertEqual(_xy(report), [(0.0, 2.0)])
        self.assertTrue(report["points"][0]["tangent"])
        self.assertEqual(report["points"][0]["params"]["e"]["angle"], 0.0)

    def test_circle_and_ellipse_cross_four_times(self) -> None:
        report = find_object_intersections(circle_shape("c", (0, 0), 3), ellipse_shape("e", (0, 0), 4, 2, 0))
        # x^2 + y^2 = 9 and x^2/16 + y^2/4 = 1: x^2 = 20/3, y^2 = 7/3
        x, y = math.sqrt(20 / 3), math.sqrt(7 / 3)
        self.assertPoints(report, [(-x, -y), (-x, y), (x, -y), (x, y)])

    def test_circle_inscribed_in_an_ellipse_is_tangent_twice(self) -> None:
        report = find_object_intersections(circle_shape("c", (0, 0), 2), ellipse_shape("e", (0, 0), 4, 2, 0))
        self.assertPoints(report, [(0.0, -2.0), (0.0, 2.0)])
        self.assertTrue(all(p.get("tangent") for p in report["points"]))

    def test_two_ellipses_at_right_angles(self) -> None:
        report = find_object_intersections(
            ellipse_shape("e1", (0, 0), 4, 2, 0), ellipse_shape("e2", (0, 0), 4, 2, math.pi / 2)
        )
        v = 4 / math.sqrt(5)
        self.assertPoints(report, [(-v, -v), (-v, v), (v, -v), (v, v)])

    def test_ellipses_touching_externally(self) -> None:
        report = find_object_intersections(ellipse_shape("e1", (0, 0), 4, 2, 0), ellipse_shape("e2", (7, 0), 3, 1, 0))
        self.assertEqual(_xy(report), [(4.0, 0.0)])
        self.assertTrue(report["points"][0]["tangent"])

    def test_same_ellipse_described_two_ways_overlaps(self) -> None:
        report = find_object_intersections(
            ellipse_shape("e1", (0, 0), 4, 2, 0), ellipse_shape("e2", (0, 0), 2, 4, math.pi / 2)
        )
        self.assertEqual(report["overlaps"], [{"kind": "ellipse"}])
        turned = find_object_intersections(
            ellipse_shape("e1", (1, 1), 4, 2, 0.5), ellipse_shape("e2", (1, 1), 4, 2, 0.5 + math.pi)
        )
        self.assertEqual(turned["overlaps"], [{"kind": "ellipse"}])

    def test_random_rotated_ellipses_are_accurate(self) -> None:
        rng = random.Random(11)
        counts = set()
        for _ in range(150):
            e1 = ellipse_shape(
                "e1",
                (rng.uniform(-2, 2), rng.uniform(-2, 2)),
                rng.uniform(1, 5),
                rng.uniform(0.3, 3),
                rng.uniform(0, 3),
            )
            e2 = ellipse_shape(
                "e2",
                (rng.uniform(-2, 2), rng.uniform(-2, 2)),
                rng.uniform(1, 5),
                rng.uniform(0.3, 3),
                rng.uniform(0, 3),
            )
            assert isinstance(e1, EllipseShape) and isinstance(e2, EllipseShape)
            report = find_object_intersections(e1, e2)
            counts.add(len(report["points"]))
            self.assertIn(len(report["points"]), (0, 1, 2, 3, 4))
            for point in report["points"]:
                self.assertLess(abs(e1.implicit(point["x"], point["y"])), 1e-8)
                self.assertLess(abs(e2.implicit(point["x"], point["y"])), 1e-8)
        self.assertTrue({0, 2, 4} <= counts)


class TestCurves(_Assertions):
    def setUp(self) -> None:
        self.parabola = FunctionShape("f", lambda x: x * x, -10, 10)

    def test_function_and_segment(self) -> None:
        report = find_object_intersections(self.parabola, line_shape("s", (-3, 1), (3, 1)))
        self.assertPoints(report, [(-1.0, 1.0), (1.0, 1.0)])
        self.assertEqual(report["points"][0]["params"], {"s": {"t": 0.3333333333}})

    def test_function_tangent_to_a_segment(self) -> None:
        report = find_object_intersections(self.parabola, line_shape("s", (-3, 0), (3, 0)))
        self.assertEqual(_xy(report), [(0.0, 0.0)])
        self.assertTrue(report["points"][0]["tangent"])

    def test_tangency_off_the_sample_grid_is_located_precisely(self) -> None:
        shifted = FunctionShape("f", lambda x: (x - 0.123456789) ** 2 + 1, -10, 10)
        report = find_object_intersections(shifted, line_shape("s", (-5, 1), (5, 1)))
        self.assertPoints(report, [(0.123456789, 1.0)], tol=1e-9)
        self.assertTrue(report["points"][0]["tangent"])

    def test_crossing_at_an_inflection_point_is_a_tangency(self) -> None:
        cubic = FunctionShape("g", lambda x: x**3, -10, 10)
        report = find_object_intersections(cubic, line_shape("s", (-3, 0), (3, 0)))
        self.assertEqual(_xy(report), [(0.0, 0.0)])
        self.assertTrue(report["points"][0]["tangent"])

    def test_vertical_segment(self) -> None:
        report = find_object_intersections(self.parabola, line_shape("s", (2, -10), (2, 10)))
        self.assertEqual(_xy(report), [(2.0, 4.0)])

    def test_function_and_circle(self) -> None:
        report = find_object_intersections(self.parabola, circle_shape("c", (0, 0), 2))
        # x^2 + x^4 = 4
        y = (-1 + math.sqrt(17)) / 2
        self.assertPoints(report, [(-math.sqrt(y), y), (math.sqrt(y), y)])

    def test_sine_and_rotated_ellipse(self) -> None:
        ellipse = ellipse_shape("e", (0, 0), 3, 1, 0.2)
        assert isinstance(ellipse, EllipseShape)
        report = find_object_intersections(FunctionShape("f", math.sin, -10, 10), ellipse)
        self.assertEqual(len(report["points"]), 2)
        for point in report["points"]:
            self.assertLess(abs(ellipse.implicit(point["x"], point["y"])), 1e-9)
            self.assertAlmostEqual(point["y"], math.sin(point["x"]), places=9)

    def test_poles_are_not_intersections(self) -> None:
        tangent = FunctionShape(
            "t", math.tan, -5, 5, breakpoints=[-3 * math.pi / 2, -math.pi / 2, math.pi / 2, 3 * math.pi / 2]
        )
        report = find_object_intersections(tangent, line_shape("s", (-5, 1), (5, 1), False))
        self.assertPoints(report, [(-3 * math.pi / 4, 1.0), (math.pi / 4, 1.0), (5 * math.pi / 4, 1.0)])
        reciprocal = FunctionShape("r", lambda x: 1 / x, -5, 5, breakpoints=[0.0])
        self.assertEqual(_xy(find_object_intersections(reciprocal, line_shape("s", (-5, 0.5), (5, 0.5)))), [(2.0, 0.5)])

    def test_function_along_a_segment_is_an_overlap(self) -> None:
        report = find_object_intersections(
            FunctionShape("g", lambda x: 0.1 * x, -10, 10), line_shape("s", (0, 0), (5, 0.5))
        )
        self.assertEqual(report["points"], [])
        self.assertEqual(report["overlaps"], [{"kind": "curve", "start": [0.0, 0.0], "end": [5.0, 0.5]}])

    def test_partial_overlap_ends_where_the_function_bends_away(self) -> None:
        report = find_object_intersections(FunctionShape("f", abs, -5, 5), line_shape("s", (-2, -2), (3, 3)))
        self.assertEqual(report["overlaps"], [{"kind": "curve", "start": [0.0, 0.0], "end": [3.0, 3.0]}])
        self.assertEqual(report["points"], [])

    def test_upper_semicircle_function_overlaps_the_circle(self) -> None:
        report = find_object_intersections(
            FunctionShape("g", lambda x: math.sqrt(1 - x * x), -1, 1), circle_shape("c", (0, 0), 1)
        )
        self.assertEqual(report["overlaps"], [{"kind": "curve", "start": [-1.0, 0.0], "end": [1.0, 0.0]}])

    def test_function_outside_the_object_has_a_note(self) -> None:
        report = find_object_intersections(FunctionShape("f", lambda x: x, 10, 20), circle_shape("c", (0, 0), 2))
        self.assertEqual(report["points"], [])
        self.assertIn("not plotted", report["notes"][0])

    def test_two_functions(self) -> None:
        report = find_object_intersections(FunctionShape("g", lambda x: x + 2, -10, 10), self.parabola)
        self.assertEqual(report["points"], [{"x": -1.0, "y": 1.0}, {"x": 2.0, "y": 4.0}])

    def test_function_range_limits_the_search(self) -> None:
        report = find_object_intersections(FunctionShape("g", lambda x: x + 2, 0, 10), self.parabola)
        self.assertEqual(_xy(report), [(2.0, 4.0)])

    def test_parametric_curve_and_segment(self) -> None:
        unit = ParametricShape("p", math.cos, math.sin, 0, 2 * math.pi)
        report = find_object_intersections(unit, line_shape("s", (-2, 0.5), (2, 0.5)))
        self.assertPoints(report, [(-math.sqrt(3) / 2, 0.5), (math.sqrt(3) / 2, 0.5)])
        self.assertAlmostEqual(report["points"][0]["params"]["p"]["t"], 5 * math.pi / 6, places=9)

    def test_parametric_curve_tangent_to_a_circle(self) -> None:
        stretched = ParametricShape("p", lambda t: 2 * math.cos(t), math.sin, 0, 2 * math.pi)
        report = find_object_intersections(stretched, circle_shape("c", (0, 0), 1))
        self.assertPoints(report, [(0.0, -1.0), (0.0, 1.0)])
        self.assertTrue(all(p.get("tangent") for p in report["points"]))

    def test_parametric_curve_and_function(self) -> None:
        curve = ParametricShape("p", lambda t: t, lambda t: t * t, -3, 3)
        report = find_object_intersections(curve, FunctionShape("f", lambda x: 1.0, -10, 10))
        self.assertPoints(report, [(-1.0, 1.0), (1.0, 1.0)])

    def test_two_parametric_curves(self) -> None:
        # Two arcs of the unit circle, one walked clockwise: they share the angles [pi/2 - 1, 1]
        a = ParametricShape("p", math.cos, math.sin, 0, 1)
        b = ParametricShape("q", math.sin, math.cos, 0, 1)
        report = find_object_intersections(a, b)
        self.assertEqual(report["points"], [])
        self.assertEqual(len(report["overlaps"]), 1)
        self.assertAlmostEqual(report["overlaps"][0]["start"][0], math.cos(math.pi / 2 - 1), places=9)
        self.assertAlmostEqual(report["overlaps"][0]["end"][0], math.cos(1), places=9)
        parabola = ParametricShape("q", lambda u: u, lambda u: u * u, -2, 2)
        crossing = find_object_intersections(ParametricShape("p", lambda u: u, lambda u: 2 - u * u, -2, 2), parabola)
        self.assertPoints(crossing, [(-1.0, 1.0), (1.0, 1.0)])
        self.assertEqual(crossing["points"][0]["params"], {"p": {"t": -1.0}, "q": {"t": -1.0}})


class TestDegenerateAndReport(_Assertions):
    def test_zero_length_segment_is_a_point(self) -> None:
        point = line_shape("s", (1, 1), (1, 1))
        self.assertIsInstance(point, PointShape)
        report = find_object_intersections(point, circle_shape("c", (0, 0), math.sqrt(2)))
        self.assertEqual(_xy(report), [(1.0, 1.0)])
        self.assertIn("zero length", report["notes"][0])
        off = find_object_intersections(point, circle_shape("c", (0, 0), 1))
        self.assertEqual(off["points"], [])

    def test_zero_radius_circle_on_a_parametric_curve(self) -> None:
        dot = circle_shape("c0", (0.6, 0.8), 0)
        self.assertIsInstance(dot, PointShape)
        report = find_object_intersections(ParametricShape("p", math.cos, math.sin, 0, 2 * math.pi), dot)
        self.assertEqual(_xy(report), [(0.6, 0.8)])
        self.assertNotIn("tangent", report["points"][0])

    def test_ellipse_with_a_zero_radius_is_its_axis(self) -> None:
        axis = ellipse_shape("e", (0, 0), 3, 0, 0)
        self.assertIsInstance(axis, LineShape)
        report = find_object_intersections(axis, circle_shape("c", (0, 0), 2))
        self.assertEqual(_xy(report), [(-2.0, 0.0), (2.0, 0.0)])
        self.assertIn("zero radius", report["notes"][0])

    def test_same_name_twice_raises(self) -> None:
        with self.assertRaises(ValueError):
            find_object_intersections(circle_shape("c", (0, 0), 1), circle_shape("c", (1, 0), 1))

    def test_order_of_the_objects_does_not_change_the_points(self) -> None:
        circle, segment = circle_shape("c", (0, 0), 3), line_shape("s", (-5, 1), (5, 2))
        self.assertEqual(
            find_object_intersections(circle, segment)["points"], find_object_intersections(segment, circle)["points"]
        )

    def test_results_are_capped_and_flagged(self) -> None:
        wave = FunctionShape("f", lambda x: math.sin(10 * x), -20, 20)
        report = find_object_intersections(wave, line_shape("s", (-20, 0), (20, 0)), max_results=5)
        self.assertEqual(len(report["points"]), 5)
        self.assertTrue(report["truncated"])
        self.assertGreater(report["total_found"], 100)
        xs = [p["x"] for p in report["points"]]
        self.assertEqual(xs, sorted(xs))


class TestScanRoots(unittest.TestCase):
    def test_close_crossing_pair_between_samples_is_split(self) -> None:
        # Two roots 1e-4 apart, far closer than the 0.02 sample spacing
        roots = scan_roots(lambda x: (x - 0.3) * (x - 0.3001), -5, 5, samples=500)
        self.assertEqual(len(roots), 2)
        self.assertAlmostEqual(roots[0].x, 0.3, places=12)
        self.assertAlmostEqual(roots[1].x, 0.3001, places=12)
        self.assertFalse(roots[0].touching)

    def test_dip_below_zero_within_rounding_stays_one_touching_root(self) -> None:
        roots = scan_roots(lambda x: (x - 0.3) ** 2 - 1e-20, -5, 5, samples=500)
        self.assertEqual(len(roots), 1)
        self.assertTrue(roots[0].touching)

    def test_touching_and_zero_run(self) -> None:
        self.assertTrue(scan_roots(lambda x: (x - 1) ** 2, -3, 3)[0].touching)
        run = scan_roots(lambda x: 0.0 if 1 <= x <= 2 else x - 1 if x < 1 else x - 2, 0.5, 3, samples=250)
        self.assertEqual(len(run), 1)
        self.assertIsNotNone(run[0].end)


class TestToleranceAndOverlapEdgeCases(_Assertions):
    """Tolerances follow the objects' size, not their offset; overlaps of closed curves."""

    def test_small_circles_far_from_the_origin_are_not_one_circle(self) -> None:
        report = find_object_intersections(circle_shape("a", (1e6, 0), 1), circle_shape("b", (1e6 + 1e-5, 0), 1))
        self.assertEqual(report["overlaps"], [])
        self.assertEqual(len(report["points"]), 2)
        tiny = find_object_intersections(
            circle_shape("a", (1e6, 1e6), 1e-6), circle_shape("b", (1e6 + 1e-6, 1e6), 1e-6)
        )
        self.assertEqual(tiny["overlaps"], [])
        self.assertEqual(len(tiny["points"]), 2)

    def test_close_parallel_segments_far_from_the_origin_do_not_overlap(self) -> None:
        report = find_object_intersections(
            line_shape("s1", (1e6, 1e6), (1e6 + 1, 1e6)), line_shape("s2", (1e6, 1e6 + 1e-4), (1e6 + 1, 1e6 + 1e-4))
        )
        self.assertEqual(report["overlaps"], [])
        self.assertEqual(report["points"], [])
        self.assertIn("parallel", report["notes"][0])

    def test_identical_objects_far_from_the_origin_still_coincide(self) -> None:
        circles = find_object_intersections(circle_shape("a", (1e6, 1e6), 1e-3), circle_shape("b", (1e6, 1e6), 1e-3))
        self.assertEqual(circles["overlaps"], [{"kind": "circle"}])
        segments = find_object_intersections(
            line_shape("s1", (1e6, 1e6), (1e6 + 2, 1e6)), line_shape("s2", (1e6 + 1, 1e6), (1e6 + 3, 1e6))
        )
        self.assertEqual(len(segments["overlaps"]), 1)

    def test_nearly_tangent_line_on_a_large_circle_meets_it_twice(self) -> None:
        y = 1e6 - 1e-7
        report = find_object_intersections(line_shape("s", (-10, y), (10, y)), circle_shape("c", (0, 0), 1e6))
        # 1e6 - y is exact (Sterbenz), so this is the true half-chord of the line as stored
        half = math.sqrt((1e6 - y) * (1e6 + y))
        self.assertPoints(report, [(-half, y), (half, y)], tol=1e-6)
        self.assertFalse(any(p.get("tangent") for p in report["points"]))

    def test_exact_tangencies_far_from_the_origin_are_one_point(self) -> None:
        line = find_object_intersections(
            line_shape("s", (1e6 - 5, 1e6 + 3), (1e6 + 5, 1e6 + 3)), circle_shape("c", (1e6, 1e6), 3)
        )
        self.assertEqual(_xy(line), [(1e6, 1e6 + 3)])
        self.assertTrue(line["points"][0]["tangent"])
        circles = find_object_intersections(circle_shape("a", (1e6, 0), 2), circle_shape("b", (1e6 + 5, 0), 3))
        self.assertEqual(_xy(circles), [(1e6 + 2, 0.0)])
        self.assertTrue(circles["points"][0]["tangent"])

    def test_closed_parametric_curve_on_an_identical_circle_or_ellipse_overlaps(self) -> None:
        unit = ParametricShape("p", math.cos, math.sin, 0, 2 * math.pi)
        report = find_object_intersections(unit, circle_shape("c", (0, 0), 1))
        self.assertEqual(report["points"], [])
        self.assertEqual(report["overlaps"], [{"kind": "circle"}])
        stretched = ParametricShape("p", lambda t: 2 * math.cos(t), math.sin, 0, 2 * math.pi)
        ellipse = find_object_intersections(stretched, ellipse_shape("e", (0, 0), 2, 1, 0))
        self.assertEqual(ellipse["points"], [])
        self.assertEqual(ellipse["overlaps"], [{"kind": "ellipse"}])

    def test_closed_parametric_curve_on_an_arc_gives_one_overlap_and_no_stray_point(self) -> None:
        unit = ParametricShape("p", math.cos, math.sin, 0, 2 * math.pi)
        report = find_object_intersections(unit, circle_shape("a", (0, 0), 1, arc_start=0.0, arc_sweep=1.0))
        self.assertEqual(report["points"], [])
        self.assertEqual(
            report["overlaps"], [{"kind": "curve", "start": [1.0, 0.0], "end": [0.5403023059, 0.8414709848]}]
        )

    def test_arc_across_the_seam_of_a_closed_curve_is_one_overlap(self) -> None:
        unit = ParametricShape("p", math.cos, math.sin, 0, 2 * math.pi)
        report = find_object_intersections(unit, circle_shape("a", (0, 0), 1, arc_start=-0.5, arc_sweep=1.0))
        self.assertEqual(report["points"], [])
        self.assertEqual(len(report["overlaps"]), 1)
        overlap = report["overlaps"][0]
        self.assertAlmostEqual(overlap["start"][0], math.cos(0.5), places=9)
        self.assertAlmostEqual(overlap["start"][1], -math.sin(0.5), places=9)
        self.assertAlmostEqual(overlap["end"][1], math.sin(0.5), places=9)

    def test_flattened_ellipse_reports_its_angle(self) -> None:
        report = find_object_intersections(ellipse_shape("e", (0, 0), 3, 0, 0), circle_shape("c", (0, 0), 2))
        angles = [p["params"]["e"] for p in report["points"]]
        self.assertEqual([sorted(a) for a in angles], [["angle"], ["angle"]])
        # x = 3 cos(angle): -2 and 2
        self.assertAlmostEqual(angles[0]["angle"], math.acos(-2 / 3), places=9)
        self.assertAlmostEqual(angles[1]["angle"], math.acos(2 / 3), places=9)
        upright = find_object_intersections(ellipse_shape("e", (0, 0), 0, 3, 0), line_shape("s", (-1, 1.5), (1, 1.5)))
        self.assertAlmostEqual(upright["points"][0]["params"]["e"]["angle"], math.asin(0.5), places=9)

    def test_nearly_identical_ellipses_touch_instead_of_overlapping(self) -> None:
        report = find_object_intersections(
            ellipse_shape("e1", (0, 0), 4, 2, 0), ellipse_shape("e2", (0, 0), 4 + 1e-9, 2, 0)
        )
        self.assertEqual(report["overlaps"], [])
        self.assertPoints(report, [(0.0, -2.0), (0.0, 2.0)], tol=1e-6)
        self.assertTrue(all(p.get("tangent") for p in report["points"]))


class TestTangenciesFarFromTheOrigin(_Assertions):
    """Tangent objects built from rounded coordinates (as draw_tangent_line builds them) stay tangent."""

    def _assert_one_tangent_point(self, report: Dict[str, Any], label: str) -> None:
        self.assertEqual(len(report["points"]), 1, f"{label}: {report['points']}")
        self.assertTrue(report["points"][0].get("tangent"), label)

    def test_tangent_lines_to_circles(self) -> None:
        rng = random.Random(21)
        for offset in (500.0, 1000.0):
            for _ in range(150):
                cx, cy = offset * rng.choice((-1, 1)), offset * rng.uniform(-1, 1)
                r, theta = rng.uniform(0.3, 5.0), rng.uniform(0, 2 * math.pi)
                px, py = cx + r * math.cos(theta), cy + r * math.sin(theta)
                tx, ty = -math.sin(theta), math.cos(theta)
                line = line_shape("s", (px - 2 * tx, py - 2 * ty), (px + 2 * tx, py + 2 * ty))
                self._assert_one_tangent_point(find_object_intersections(line, circle_shape("c", (cx, cy), r)), "line")

    def test_tangent_lines_to_rotated_ellipses(self) -> None:
        rng = random.Random(22)
        for offset in (500.0, 1000.0):
            for _ in range(150):
                center = (offset * rng.choice((-1, 1)), offset * rng.uniform(-1, 1))
                ellipse = ellipse_shape("e", center, rng.uniform(1.0, 5.0), rng.uniform(0.3, 3.0), rng.uniform(0, 3))
                assert isinstance(ellipse, EllipseShape)
                theta = rng.uniform(0, 2 * math.pi)
                (px, py), (dx, dy) = ellipse.point_at_angle(theta), ellipse.derivative_at_angle(theta)
                norm = math.hypot(dx, dy)
                tx, ty = dx / norm, dy / norm
                line = line_shape("s", (px - 2 * tx, py - 2 * ty), (px + 2 * tx, py + 2 * ty))
                self._assert_one_tangent_point(find_object_intersections(line, ellipse), "ellipse")

    def test_touching_circles(self) -> None:
        rng = random.Random(23)
        for offset in (500.0, 1000.0):
            for _ in range(150):
                cx, cy = offset * rng.choice((-1, 1)), offset * rng.uniform(-1, 1)
                r1, r2, theta = rng.uniform(0.3, 5.0), rng.uniform(0.3, 5.0), rng.uniform(0, 2 * math.pi)
                outside = (cx + (r1 + r2) * math.cos(theta), cy + (r1 + r2) * math.sin(theta))
                big, small = max(r1, r2), min(r1, r2)
                inside = (cx + (big - small) * math.cos(theta), cy + (big - small) * math.sin(theta))
                first = circle_shape("a", (cx, cy), r1)
                self._assert_one_tangent_point(
                    find_object_intersections(first, circle_shape("b", outside, r2)), "outer"
                )
                self._assert_one_tangent_point(
                    find_object_intersections(circle_shape("a", (cx, cy), big), circle_shape("b", inside, small)),
                    "inner",
                )

    def test_circle_touching_an_ellipse(self) -> None:
        rng = random.Random(24)
        for offset in (500.0, 1000.0):
            for _ in range(60):
                center = (offset * rng.choice((-1, 1)), offset * rng.uniform(-1, 1))
                ellipse = ellipse_shape("e", center, rng.uniform(2.0, 5.0), rng.uniform(1.0, 2.0), rng.uniform(0, 3))
                assert isinstance(ellipse, EllipseShape)
                theta = rng.uniform(0, 2 * math.pi)
                (px, py), (dx, dy) = ellipse.point_at_angle(theta), ellipse.derivative_at_angle(theta)
                norm = math.hypot(dx, dy)
                r = rng.uniform(0.1, 0.5)
                # Outward normal of a counter-clockwise ellipse
                circle = circle_shape("c", (px + r * dy / norm, py - r * dx / norm), r)
                self._assert_one_tangent_point(find_object_intersections(circle, ellipse), "circle/ellipse")

    def test_far_points_print_only_the_digits_the_inputs_resolve(self) -> None:
        report = find_object_intersections(circle_shape("a", (1e6, 0), 1), circle_shape("b", (1e6 + 1e-5, 0), 1))
        self.assertEqual(_xy(report), [(1000000.000005, -1.0), (1000000.000005, 1.0)])
        tiny = find_object_intersections(
            circle_shape("a", (1e6, 1e6), 1e-6), circle_shape("b", (1e6 + 1e-6, 1e6), 1e-6)
        )
        self.assertEqual(_xy(tiny), [(1000000.0000005, 999999.999999134), (1000000.0000005, 1000000.000000866)])
        # Near the origin the 10 significant digits are unchanged
        near = find_object_intersections(line_shape("s", (-3, 1), (3, 1)), circle_shape("c", (0, 0), 2))
        self.assertEqual(_xy(near), [(-1.732050808, 1.0), (1.732050808, 1.0)])


class TestPolygons(_Assertions):
    """A polygon is its edges, merged: vertex points once, with edges, vertex and tangency."""

    def setUp(self) -> None:
        self.triangle = polygon_shape("ABC", [(0, 0), (4, 0), (0, 3)], ["A", "B", "C"])

    def test_line_across_two_edges(self) -> None:
        report = find_object_intersections(self.triangle, line_shape("s", (-1, 1), (5, 1)))
        self.assertEqual(
            report["points"],
            [
                {
                    "x": 0.0,
                    "y": 1.0,
                    "params": {"s": {"t": 0.1666666667}, "ABC": {"edge": 2, "t": 0.6666666667}},
                    "edges": {"ABC": ["CA"]},
                },
                {
                    "x": 2.666666667,
                    "y": 1.0,
                    "params": {"s": {"t": 0.6111111111}, "ABC": {"edge": 1, "t": 0.3333333333}},
                    "edges": {"ABC": ["BC"]},
                },
            ],
        )

    def test_crossing_through_a_vertex_is_one_point(self) -> None:
        segment = line_shape("s", (6, -1), (2, 1))
        report = find_object_intersections(self.triangle, segment)
        self.assertEqual(
            report["points"],
            [
                {
                    "x": 4.0,
                    "y": 0.0,
                    "params": {"s": {"t": 0.5}, "ABC": {"edge": 1, "t": 0.0}},
                    "edges": {"ABC": ["AB", "BC"]},
                    "vertex": {"ABC": "B"},
                }
            ],
        )
        line = find_object_intersections(self.triangle, line_shape("s", (6, -1), (2, 1), bounded=False))
        self.assertEqual(_xy(line), [(0.0, 2.0), (4.0, 0.0)])
        self.assertFalse(any(p.get("tangent") for p in line["points"]))

    def test_line_touching_a_vertex_from_outside_is_tangent(self) -> None:
        for segment in (line_shape("s", (4, -2), (4, 2)), line_shape("s", (3, -1), (5, 1))):
            report = find_object_intersections(self.triangle, segment)
            self.assertEqual(_xy(report), [(4.0, 0.0)])
            self.assertTrue(report["points"][0]["tangent"])
            self.assertEqual(report["points"][0]["vertex"], {"ABC": "B"})

    def test_circle_tangent_to_an_edge(self) -> None:
        report = find_object_intersections(self.triangle, circle_shape("c", (2, -1), 1))
        self.assertEqual(_xy(report), [(2.0, 0.0)])
        self.assertTrue(report["points"][0]["tangent"])
        self.assertEqual(report["points"][0]["edges"], {"ABC": ["AB"]})
        self.assertNotIn("vertex", report["points"][0])

    def test_circle_through_a_vertex_crosses_or_touches(self) -> None:
        # Centre below A: the circle passes through A, entering the triangle
        crossing = find_object_intersections(self.triangle, circle_shape("c", (1, -1), math.sqrt(2)))
        at_a = [p for p in crossing["points"] if (p["x"], p["y"]) == (0.0, 0.0)]
        self.assertEqual(len(at_a), 1)
        self.assertNotIn("tangent", at_a[0])
        # Centre outside the corner at A: the circle only touches A
        touching = find_object_intersections(self.triangle, circle_shape("c", (-1, -1), math.sqrt(2)))
        self.assertEqual(_xy(touching), [(0.0, 0.0)])
        self.assertTrue(touching["points"][0]["tangent"])

    def test_segment_along_an_edge_is_an_overlap(self) -> None:
        report = find_object_intersections(self.triangle, line_shape("s", (1, 0), (6, 0)))
        self.assertEqual(report["points"], [])
        self.assertEqual(report["overlaps"], [{"kind": "segment", "start": [1.0, 0.0], "end": [4.0, 0.0]}])
        line = find_object_intersections(self.triangle, line_shape("s", (1, 0), (2, 0), bounded=False))
        self.assertEqual(line["overlaps"], [{"kind": "segment", "start": [0.0, 0.0], "end": [4.0, 0.0]}])
        self.assertEqual(line["points"], [])

    def test_polygons_crossing(self) -> None:
        square = polygon_shape("KLMN", [(1, -1), (3, -1), (3, 1), (1, 1)], ["K", "L", "M", "N"])
        report = find_object_intersections(self.triangle, square)
        self.assertEqual(_xy(report), [(1.0, 0.0), (2.666666667, 1.0), (3.0, 0.0), (3.0, 0.75)])
        self.assertEqual(report["points"][0]["edges"], {"ABC": ["AB"], "KLMN": ["NK"]})
        self.assertEqual(report["points"][3]["params"]["KLMN"], {"edge": 1, "t": 0.875})
        self.assertFalse(any(p.get("tangent") for p in report["points"]))

    def test_polygons_sharing_an_edge_overlap(self) -> None:
        below = polygon_shape("DEFG", [(0, 0), (4, 0), (4, -2), (0, -2)], ["D", "E", "F", "G"])
        report = find_object_intersections(self.triangle, below)
        self.assertEqual(report["points"], [])
        self.assertEqual(report["overlaps"], [{"kind": "segment", "start": [0.0, 0.0], "end": [4.0, 0.0]}])

    def test_polygons_touching_at_a_vertex(self) -> None:
        outside = polygon_shape("PRS", [(4, 0), (6, -1), (6, 1)], ["P", "R", "S"])
        report = find_object_intersections(self.triangle, outside)
        self.assertEqual(len(report["points"]), 1)
        point = report["points"][0]
        self.assertEqual((point["x"], point["y"]), (4.0, 0.0))
        self.assertEqual(point["vertex"], {"ABC": "B", "PRS": "P"})
        self.assertEqual(point["edges"], {"ABC": ["AB", "BC"], "PRS": ["SP", "PR"]})
        self.assertTrue(point["tangent"])
        # A corner reaching into the other polygon crosses its boundary
        reaching = polygon_shape("PRS", [(4, 0), (1, 1), (6, 1)], ["P", "R", "S"])
        crossing = find_object_intersections(self.triangle, reaching)
        at_b = [p for p in crossing["points"] if (p["x"], p["y"]) == (4.0, 0.0)]
        self.assertEqual(len(at_b), 1)
        self.assertNotIn("tangent", at_b[0])

    def test_vertex_on_the_other_polygons_edge(self) -> None:
        outside = polygon_shape("PRS", [(2, 0), (3, -2), (1, -2)], ["P", "R", "S"])
        touching = find_object_intersections(self.triangle, outside)
        self.assertEqual(_xy(touching), [(2.0, 0.0)])
        self.assertTrue(touching["points"][0]["tangent"])
        self.assertEqual(touching["points"][0]["vertex"], {"PRS": "P"})
        self.assertEqual(touching["points"][0]["edges"]["ABC"], ["AB"])
        poking = polygon_shape("PRS", [(2, 0), (2.5, 0.5), (1, -2)], ["P", "R", "S"])
        crossing = find_object_intersections(self.triangle, poking)
        self.assertEqual(_xy(crossing), [(2.0, 0.0), (2.2, 0.0)])
        self.assertFalse(any(p.get("tangent") for p in crossing["points"]))

    def test_concave_polygon_reflex_vertex(self) -> None:
        arrow = polygon_shape("W", [(0, 0), (4, 0), (4, 4), (2, 1), (0, 4)], ["A", "B", "C", "D", "E"])
        # y = 1 runs inside the polygon on both sides of the reflex corner D: it touches there
        through = find_object_intersections(arrow, line_shape("s", (-1, 1), (5, 1)))
        self.assertEqual(_xy(through), [(0.0, 1.0), (2.0, 1.0), (4.0, 1.0)])
        self.assertEqual(through["points"][1]["vertex"], {"W": "D"})
        self.assertTrue(through["points"][1]["tangent"])
        above = find_object_intersections(arrow, line_shape("s", (-1, 2), (5, 2)))
        self.assertEqual(_xy(above), [(0.0, 2.0), (1.333333333, 2.0), (2.666666667, 2.0), (4.0, 2.0)])
        self.assertEqual([p["edges"]["W"] for p in above["points"]], [["EA"], ["DE"], ["CD"], ["BC"]])

    def test_curves_through_a_vertex(self) -> None:
        entering = ParametricShape("v", lambda u: 4 + u, lambda u: u * u, -1, 1)
        report = find_object_intersections(self.triangle, entering)
        at_b = [p for p in report["points"] if p.get("vertex")]
        self.assertEqual(len(at_b), 1)
        self.assertNotIn("tangent", at_b[0])
        self.assertEqual(len(report["points"]), 2)
        outside = ParametricShape("w", lambda u: 4 + u, lambda u: -u * u, -1, 1)
        touching = find_object_intersections(self.triangle, outside)
        self.assertEqual(_xy(touching), [(4.0, 0.0)])
        self.assertTrue(touching["points"][0]["tangent"])
        parabola = find_object_intersections(self.triangle, FunctionShape("f", lambda x: x * x, -5, 5))
        self.assertEqual(parabola["points"][0]["vertex"], {"ABC": "A"})
        self.assertNotIn("tangent", parabola["points"][0])

    def test_order_of_the_objects_does_not_change_the_points(self) -> None:
        segment = line_shape("s", (6, -1), (2, 1), bounded=False)
        self.assertEqual(
            find_object_intersections(self.triangle, segment), find_object_intersections(segment, self.triangle)
        )
        square = polygon_shape("KLMN", [(1, -1), (3, -1), (3, 1), (1, 1)])
        self.assertEqual(
            find_object_intersections(self.triangle, square), find_object_intersections(square, self.triangle)
        )

    def test_far_from_the_origin(self) -> None:
        far = polygon_shape("T", [(1e6, 1e6), (1e6 + 4, 1e6), (1e6, 1e6 + 3)])
        report = find_object_intersections(far, line_shape("s", (1e6 + 4, 1e6 - 2), (1e6 + 4, 1e6 + 2)))
        self.assertEqual(_xy(report), [(1e6 + 4, 1e6)])
        self.assertTrue(report["points"][0]["tangent"])
        self.assertEqual(report["points"][0]["vertex"], {"T": "V2"})
        crossing = find_object_intersections(far, line_shape("s", (1e6 + 6, 1e6 - 1), (1e6 + 2, 1e6 + 1)))
        self.assertEqual(_xy(crossing), [(1e6 + 4, 1e6)])
        self.assertNotIn("tangent", crossing["points"][0])

    def test_needs_three_vertices(self) -> None:
        with self.assertRaises(ValueError):
            polygon_shape("P", [(0, 0), (1, 0)])

    def test_vertex_at_the_seam_of_a_closed_curve(self) -> None:
        # The curve's parameter ends (t = 0 and 2*pi) are at the vertex: probes wrap the seam
        unit = ParametricShape("c", math.cos, math.sin, 0, 2 * math.pi)
        wedge = polygon_shape("T", [(1, 0), (2, 1), (2, -1)])
        touching = find_object_intersections(unit, wedge)
        self.assertEqual(_xy(touching), [(1.0, 0.0)])
        self.assertTrue(touching["points"][0]["tangent"])
        same_as_circle = find_object_intersections(circle_shape("c", (0, 0), 1), wedge)["points"][0]
        self.assertEqual(
            (same_as_circle["x"], same_as_circle["y"], same_as_circle["tangent"], same_as_circle["vertex"]),
            (1.0, 0.0, True, touching["points"][0]["vertex"]),
        )
        circle = ParametricShape("c", lambda u: 2 + 2 * math.cos(u), lambda u: 2 * math.sin(u), 0, 2 * math.pi)
        square = polygon_shape("S", [(0, 0), (4, 0), (4, 4), (0, 4)])
        crossing = find_object_intersections(circle, square)
        self.assertEqual(_xy(crossing), [(0.0, 0.0), (4.0, 0.0)])
        self.assertFalse(any(p.get("tangent") for p in crossing["points"]))

    def test_open_curve_ending_at_a_vertex_runs_on_straight(self) -> None:
        square = polygon_shape("S", [(0, 0), (4, 0), (4, 4), (0, 4)])
        for slope, tangent in ((1.0, False), (-1.0, True)):
            curve = ParametricShape("q", lambda u: u, lambda u, m=slope: m * u, -1, 0)
            segment = line_shape("q", (-1, -slope), (0, 0))
            report = find_object_intersections(square, curve)
            self.assertEqual(_xy(report), [(0.0, 0.0)])
            self.assertEqual(bool(report["points"][0].get("tangent")), tangent)
            self.assertEqual(
                report["points"][0].get("tangent"),
                find_object_intersections(square, segment)["points"][0].get("tangent"),
            )

    def test_repeated_vertices_are_skipped(self) -> None:
        repeated_start = polygon_shape("P", [(0, 0), (0, 0), (4, 0), (4, 4), (0, 4)])
        corner = find_object_intersections(repeated_start, line_shape("s", (-1, 1), (1, -1), bounded=False))
        self.assertEqual(_xy(corner), [(0.0, 0.0)])
        self.assertTrue(corner["points"][0]["tangent"])
        self.assertEqual(corner["points"][0]["edges"], {"P": ["V5V1", "V2V3"]})
        repeated_middle = polygon_shape("P", [(0, 0), (4, 0), (4, 0), (4, 4), (0, 4)])
        other = find_object_intersections(repeated_middle, line_shape("s", (3, -1), (5, 1), bounded=False))
        self.assertEqual(_xy(other), [(4.0, 0.0)])
        self.assertTrue(other["points"][0]["tangent"])
        self.assertEqual(other["points"][0]["edges"], {"P": ["V1V2", "V3V4"]})

    def test_tiny_polygon_far_from_the_origin_keeps_its_tangency(self) -> None:
        tiny = polygon_shape("T", [(1e6, 1e6), (1e6 + 1e-6, 1e6), (1e6, 1e6 + 1e-6)])
        report = find_object_intersections(tiny, line_shape("s", (1e6 + 1e-6, 1e6 - 1e-6), (1e6 + 1e-6, 1e6 + 1e-6)))
        self.assertEqual(len(report["points"]), 1)
        self.assertTrue(report["points"][0]["tangent"])


class TestParametricPairs(_Assertions):
    """Two parametric curves: polyline crossings refined by Newton, touches, overlaps."""

    def setUp(self) -> None:
        self.unit = ParametricShape("p", math.cos, math.sin, 0, 2 * math.pi)

    def test_two_circles_with_different_parametrisations(self) -> None:
        rational = ParametricShape("r", lambda u: 1 + (1 - u * u) / (1 + u * u), lambda u: 2 * u / (1 + u * u), -50, 50)
        report = find_object_intersections(self.unit, rational)
        h = math.sqrt(3) / 2
        self.assertPoints(report, [(0.5, -h), (0.5, h)], tol=1e-10)
        self.assertEqual(report["overlaps"], [])
        self.assertAlmostEqual(report["points"][1]["params"]["p"]["t"], math.pi / 3, places=9)
        self.assertAlmostEqual(report["points"][1]["params"]["r"]["t"], math.sqrt(3), places=9)
        self.assertFalse(any(p.get("tangent") for p in report["points"]))

    def test_lissajous_and_circle(self) -> None:
        lissajous = ParametricShape("L", lambda u: math.sin(3 * u), lambda u: math.sin(2 * u), 0, 2 * math.pi)
        circle = ParametricShape("c", lambda u: 0.8 * math.cos(u), lambda u: 0.8 * math.sin(u), 0, 2 * math.pi)
        report = find_object_intersections(lissajous, circle)
        self.assertEqual(len(report["points"]), 4)
        for point in report["points"]:
            self.assertAlmostEqual(math.hypot(point["x"], point["y"]), 0.8, places=9)
            t = point["params"]["L"]["t"]
            self.assertAlmostEqual(math.sin(3 * t), point["x"], places=8)
            self.assertAlmostEqual(math.sin(2 * t), point["y"], places=8)

    def test_well_conditioned_crossings_are_accurate(self) -> None:
        rng = random.Random(31)
        for _ in range(40):
            c1 = (rng.uniform(-3, 3), rng.uniform(-3, 3))
            c2 = (rng.uniform(-3, 3), rng.uniform(-3, 3))
            r1, r2 = rng.uniform(0.5, 3), rng.uniform(0.5, 3)
            a = ParametricShape(
                "a",
                lambda u, c=c1, r=r1: c[0] + r * math.cos(u),
                lambda u, c=c1, r=r1: c[1] + r * math.sin(u),
                0,
                2 * math.pi,
            )
            # The second circle walked clockwise, three times as fast
            b = ParametricShape(
                "b",
                lambda u, c=c2, r=r2: c[0] + r * math.cos(-3 * u),
                lambda u, c=c2, r=r2: c[1] + r * math.sin(-3 * u),
                0,
                2 * math.pi / 3,
            )
            exact = find_object_intersections(circle_shape("a", c1, r1), circle_shape("b", c2, r2))
            if any(p.get("tangent") for p in exact["points"]):
                continue
            self.assertPoints(find_object_intersections(a, b), _xy(exact), tol=1e-9)

    def test_tangent_curves_touch_once(self) -> None:
        outside = ParametricShape("q", lambda u: 2 + math.cos(u), math.sin, 0, 2 * math.pi)
        inside = ParametricShape("q", lambda u: 0.5 + 0.5 * math.cos(u), lambda u: 0.5 * math.sin(u), 0, 2 * math.pi)
        for other in (outside, inside):
            report = find_object_intersections(self.unit, other)
            self.assertEqual(_xy(report), [(1.0, 0.0)])
            self.assertTrue(report["points"][0]["tangent"])
        gap = ParametricShape("q", lambda u: 2 + 1e-6 + math.cos(u), math.sin, 0, 2 * math.pi)
        self.assertEqual(find_object_intersections(self.unit, gap)["points"], [])

    def test_tangency_off_the_sample_grid_and_flat_contact(self) -> None:
        parabola = ParametricShape("q", lambda u: u, lambda u: (u - 0.123456789) ** 2 + 1, -3, 3)
        level = ParametricShape("r", lambda u: 2 * u, lambda u: 1.0, -2, 2)
        report = find_object_intersections(parabola, level)
        self.assertPoints(report, [(0.123456789, 1.0)], tol=1e-9)
        self.assertTrue(report["points"][0]["tangent"])
        cubic = ParametricShape("q", lambda u: u, lambda u: u**3, -2, 2)
        axis = ParametricShape("r", lambda u: u, lambda u: 0.0, -3, 3)
        flat = find_object_intersections(cubic, axis)
        self.assertEqual(_xy(flat), [(0.0, 0.0)])
        self.assertTrue(flat["points"][0]["tangent"])

    def test_same_curve_with_shifted_parameter_overlaps(self) -> None:
        shifted = ParametricShape("q", lambda u: math.cos(u + 1), lambda u: math.sin(u + 1), 0, 2 * math.pi)
        report = find_object_intersections(self.unit, shifted)
        self.assertEqual(report["points"], [])
        self.assertEqual(report["overlaps"], [{"kind": "curve"}])
        doubled = ParametricShape("q", lambda u: math.cos(2 * u), lambda u: math.sin(2 * u), 0, math.pi)
        self.assertEqual(find_object_intersections(self.unit, doubled)["overlaps"], [{"kind": "curve"}])

    def test_partial_overlaps(self) -> None:
        arc = ParametricShape("q", math.cos, math.sin, 1, 2)
        report = find_object_intersections(self.unit, arc)
        self.assertEqual(report["points"], [])
        self.assertEqual(len(report["overlaps"]), 1)
        overlap = report["overlaps"][0]
        self.assertAlmostEqual(overlap["start"][0], math.cos(1), places=9)
        self.assertAlmostEqual(overlap["end"][0], math.cos(2), places=9)
        # A piece far shorter than the circle's sample step is found from its own samples
        short = ParametricShape("q", math.cos, math.sin, 0.5, 0.5005)
        tiny = find_object_intersections(self.unit, short)
        self.assertEqual(tiny["points"], [])
        self.assertEqual(len(tiny["overlaps"]), 1)
        self.assertAlmostEqual(tiny["overlaps"][0]["end"][1], math.sin(0.5005), places=12)

    def test_crossing_at_the_seam_of_a_closed_curve_is_one_point(self) -> None:
        diagonal = ParametricShape("q", lambda u: 1 + u, lambda u: u, -2, 1)
        report = find_object_intersections(self.unit, diagonal)
        self.assertPoints(report, [(0.0, -1.0), (1.0, 0.0)])

    def test_far_from_the_origin(self) -> None:
        a = ParametricShape("a", lambda u: 1e6 + math.cos(u), lambda u: 1e6 + math.sin(u), 0, 2 * math.pi)
        b = ParametricShape("b", lambda u: 1e6 + 1 + math.cos(u), lambda u: 1e6 + math.sin(u), 0, 2 * math.pi)
        report = find_object_intersections(a, b)
        h = math.sqrt(3) / 2
        self.assertPoints(report, [(1e6 + 0.5, 1e6 - h), (1e6 + 0.5, 1e6 + h)], tol=1e-15)

    def test_order_of_the_objects_does_not_change_the_result(self) -> None:
        other = ParametricShape("q", lambda u: 1 + math.cos(2 * u), lambda u: math.sin(2 * u), 0, math.pi)
        self.assertEqual(find_object_intersections(self.unit, other), find_object_intersections(other, self.unit))

    def test_near_tangent_double_crossings_keep_both_points(self) -> None:
        for gap in (1e-6, 1e-7, 1e-8, 1e-9):
            line = ParametricShape("l", lambda u: u, lambda u, g=gap: 1 - g, -2, 2)
            exact = find_object_intersections(
                circle_shape("p", (0, 0), 1), line_shape("l", (-2, 1 - gap), (2, 1 - gap))
            )
            report = find_object_intersections(self.unit, line)
            self.assertPoints(report, _xy(exact), tol=1e-8)
            self.assertFalse(any(p.get("tangent") for p in report["points"]), gap)
            parabola = ParametricShape("q", lambda u: u, lambda u: u * u, -2, 2)
            level = ParametricShape("r", lambda u: 2 * u, lambda u, g=gap: g, -2, 2)
            root = math.sqrt(gap)
            self.assertPoints(find_object_intersections(parabola, level), [(-root, gap), (root, gap)], tol=1e-8)
            other = ParametricShape("q", lambda u, g=gap: 2 - g + math.cos(u), math.sin, 0, 2 * math.pi)
            closed = find_object_intersections(circle_shape("p", (0, 0), 1), circle_shape("q", (2 - gap, 0), 1))
            self.assertPoints(find_object_intersections(self.unit, other), _xy(closed), tol=1e-8)
        # Within the tolerance the two crossings are one touching point, flagged as such
        flat = ParametricShape("l", lambda u: u, lambda u: 1 - 1e-12, -2, 2)
        touching = find_object_intersections(self.unit, flat)
        self.assertEqual(len(touching["points"]), 1)
        self.assertTrue(touching["points"][0]["tangent"])

    def test_cusps(self) -> None:
        axis = ParametricShape("x", lambda u: u, lambda u: 0.0, -3, 25)
        astroid = ParametricShape("a", lambda u: math.cos(u) ** 3, lambda u: math.sin(u) ** 3, 0, 2 * math.pi)
        through = find_object_intersections(astroid, axis)
        self.assertEqual(_xy(through), [(-1.0, 0.0), (1.0, 0.0)])
        self.assertFalse(any(p.get("tangent") for p in through["points"]))
        semicubical = ParametricShape("k", lambda u: u * u, lambda u: u**3, -1, 1)
        crossing = find_object_intersections(semicubical, axis)
        self.assertEqual(_xy(crossing), [(0.0, 0.0)])
        self.assertNotIn("tangent", crossing["points"][0])
        cycloid = ParametricShape("y", lambda u: u - math.sin(u), lambda u: 1 - math.cos(u), 0, 6 * math.pi)
        touching = find_object_intersections(cycloid, axis)
        self.assertPoints(touching, [(k * 2 * math.pi, 0.0) for k in range(4)])
        self.assertTrue(all(p.get("tangent") for p in touching["points"]))
        segment = find_object_intersections(cycloid, line_shape("s", (-1, 0), (20, 0)))
        self.assertEqual([p.get("tangent") for p in touching["points"]], [p.get("tangent") for p in segment["points"]])

    def test_high_order_contacts_are_one_tangent_point(self) -> None:
        axis = ParametricShape("x", lambda u: u, lambda u: 0.0, -3, 3)
        quartic = find_object_intersections(ParametricShape("q", lambda u: u, lambda u: u**4, -1, 1), axis)
        self.assertEqual(quartic["overlaps"], [])
        self.assertEqual(_xy(quartic), [(0.0, 0.0)])
        self.assertTrue(quartic["points"][0]["tangent"])
        # A parabola and its osculating circle at the vertex: contact of order four
        osculating = ParametricShape(
            "o", lambda u: 0.5 * math.cos(u), lambda u: 0.5 + 0.5 * math.sin(u), 0, 2 * math.pi
        )
        parabola = ParametricShape("q", lambda u: u, lambda u: u * u, -2, 2)
        report = find_object_intersections(parabola, osculating)
        self.assertEqual(report["overlaps"], [])
        self.assertEqual(len(report["points"]), 1)
        self.assertTrue(report["points"][0]["tangent"])
        self.assertAlmostEqual(report["points"][0]["x"], 0.0, delta=1e-3)

    def test_overlap_ends_land_on_the_curves_ends(self) -> None:
        upper = ParametricShape("h", math.cos, math.sin, 0, math.pi)
        report = find_object_intersections(self.unit, upper)
        self.assertEqual(report["overlaps"], [{"kind": "curve", "start": [1.0, 0.0], "end": [-1.0, 0.0]}])

    def test_work_limit_is_reported_and_bounded(self) -> None:
        start = time.perf_counter()
        # Incommensurate frequencies over a long range: no period to cut it down to
        root = math.sqrt
        lissajous = find_object_intersections(
            ParametricShape("a", lambda u: math.sin(root(2) * u), math.sin, 0, 2000),
            ParametricShape("b", lambda u: math.sin(root(3) * u), lambda u: math.sin(root(5) * u), 0, 2000),
        )
        self.assertIn("may be incomplete", lissajous["notes"][-1])
        self.assertGreater(lissajous["total_found"], 0)
        # About 0.12 s in CPython; generous for slow test machines
        self.assertLess(time.perf_counter() - start, 10.0)

    def test_curves_that_retrace_themselves_are_searched_over_one_period(self) -> None:
        turns = 200 * 2 * math.pi
        retraced = find_object_intersections(
            ParametricShape("a", math.cos, math.sin, 0, turns),
            ParametricShape("b", lambda u: 1 + math.cos(u), math.sin, 0, turns),
        )
        self.assertPoints(retraced, [(0.5, -math.sqrt(3) / 2), (0.5, math.sqrt(3) / 2)])
        self.assertEqual(retraced["notes"][-1], CURVE_PAIR_SAMPLING_NOTE)
        self.assertEqual(len(retraced["notes"]), 3)
        self.assertTrue(all("retraces itself every 6.283185307" in note for note in retraced["notes"][:2]))
        self.assertLessEqual(retraced["points"][0]["params"]["a"]["t"], 2 * math.pi)
        # A spiral is not periodic: its whole range is searched
        spiral = ParametricShape("s", lambda u: u * math.cos(u), lambda u: u * math.sin(u), 0, 30)
        self.assertEqual(find_object_intersections(spiral, self.unit)["notes"], [CURVE_PAIR_SAMPLING_NOTE])

    def test_a_period_must_hold_at_every_sample(self) -> None:
        # Periodic at a dozen spot checks, but not everywhere: the whole range is searched
        def grown(u: float) -> float:
            return 1.5 if u > 98 else 1.0

        grow = ParametricShape("g", lambda u: grown(u) * math.cos(u), lambda u: grown(u) * math.sin(u), 0, 100)
        late = find_object_intersections(grow, ParametricShape("l", lambda u: u, lambda u: -1.4, -3, 3))
        self.assertEqual(len(late["points"]), 2)
        self.assertEqual(late["notes"], [CURVE_PAIR_SAMPLING_NOTE])

        def bumped(u: float) -> float:
            return 1.5 if 60 < u < 60.5 else 1.0

        bump = ParametricShape("g", lambda u: bumped(u) * math.cos(u), lambda u: bumped(u) * math.sin(u), 0, 100)
        once = find_object_intersections(bump, ParametricShape("l", lambda u: u, lambda u: -1.05, -3, 3))
        self.assertEqual(len(once["points"]), 1)
        self.assertEqual(once["notes"], [CURVE_PAIR_SAMPLING_NOTE])
        # Retracing curves sampled too coarsely to check are searched in full, flagged when cut
        long_range = find_object_intersections(
            ParametricShape("a", lambda u: math.sin(3 * u), lambda u: math.sin(2 * u), 0, 2000),
            ParametricShape("b", lambda u: math.sin(5 * u), lambda u: math.sin(4 * u), 0, 2000),
        )
        self.assertTrue(any("may be incomplete" in note for note in long_range["notes"]))
        self.assertFalse(any("retraces itself" in note for note in long_range["notes"]))

    def test_curves_that_nearly_retrace_themselves(self) -> None:
        # Crossings on successive passes lie close together but are distinct: none is skipped
        k = 3.0001
        epicycloid = ParametricShape(
            "e",
            lambda u: (k + 1) * math.cos(u) - math.cos((k + 1) * u),
            lambda u: (k + 1) * math.sin(u) - math.sin((k + 1) * u),
            0,
            20 * math.pi,
        )
        for radius in (3.5, 4.0, 4.5, 4.9):
            circle = ParametricShape(
                "c", lambda u, r=radius: r * math.cos(u), lambda u, r=radius: r * math.sin(u), 0, 2 * math.pi
            )
            report = find_object_intersections(epicycloid, circle, max_results=1000)
            self.assertEqual((report["total_found"], report["notes"]), (60, [CURVE_PAIR_SAMPLING_NOTE]), radius)
            for point in report["points"]:
                self.assertAlmostEqual(math.hypot(point["x"], point["y"]), radius, places=8)
        target = ParametricShape(
            "c", lambda u: 0.1 + 0.7 * math.cos(u), lambda u: 0.3 + 0.7 * math.sin(u), 0, 2 * math.pi
        )
        for drift in (1e-3, 1e-4, 1e-5):
            drifting = ParametricShape("d", lambda u, d=drift: math.cos(u) + d * u, math.sin, 0, 200)
            report = find_object_intersections(drifting, target, max_results=1000)
            self.assertEqual((report["total_found"], report["notes"]), (64, [CURVE_PAIR_SAMPLING_NOTE]), drift)

    def test_crossings_hidden_between_samples(self) -> None:
        # A curve wiggling around a line by far less than its samples resolve
        axis = ParametricShape("x", lambda u: u, lambda u: 0.0, -0.5, 1.5)
        for amplitude, frequency in ((1e-6, 3000), (1e-8, 50)):
            wiggle = ParametricShape("w", lambda u: u, lambda u, a=amplitude, f=frequency: a * math.sin(f * u), 0, 1)
            report = find_object_intersections(wiggle, axis, max_results=5000)
            self.assertEqual(report["total_found"], int(frequency / math.pi) + 1)
            self.assertEqual(report["notes"], [CURVE_PAIR_SAMPLING_NOTE])
        # Circles a hair apart do not meet, and that takes no more than the budget to show
        for gap in (1e-6, 1e-8):
            outer = ParametricShape(
                "b", lambda u, g=gap: (1 + g) * math.cos(u), lambda u, g=gap: (1 + g) * math.sin(u), 0, 2 * math.pi
            )
            apart = find_object_intersections(self.unit, outer)
            self.assertEqual((apart["points"], apart["overlaps"], apart["notes"]), ([], [], [CURVE_PAIR_SAMPLING_NOTE]))

    def test_collinear_stretches_are_one_overlap(self) -> None:
        line = ParametricShape("a", lambda u: u, lambda u: u, 1, 4)
        cases = {
            "t^2": (lambda u: u * u, 4.0),
            "t^3": (lambda u: u**3, 4.0),
            "2t": (lambda u: 2 * u, 4.0),
            "sqrt": (math.sqrt, math.sqrt(2)),
        }
        for label, (f, end) in cases.items():
            piece = ParametricShape("b", f, f, 1, 2)
            for first, second in ((line, piece), (piece, line)):
                report = find_object_intersections(first, second)
                self.assertEqual(len(report["overlaps"]), 1, label)
                self.assertEqual(report["points"], [], label)
                ends = sorted([report["overlaps"][0]["start"][0], report["overlaps"][0]["end"][0]])
                start = 2.0 if label == "2t" else 1.0
                self.assertAlmostEqual(ends[0], start, places=9)
                self.assertAlmostEqual(ends[1], end, places=9)

    def test_rapidly_oscillating_curves_are_complete(self) -> None:
        wave = ParametricShape("a", lambda u: u, lambda u: math.sin(100 * u), 0, 10)
        level = ParametricShape("b", lambda u: u, lambda u: 0.5, -1, 11)
        report = find_object_intersections(wave, level, max_results=1000)
        self.assertEqual(report["notes"], [CURVE_PAIR_SAMPLING_NOTE])
        # sin(100 t) = 1/2 at 100 t = pi/6 + 2 pi k and 5 pi/6 + 2 pi k
        expected = sorted(
            [(math.pi / 6 + 2 * math.pi * k) / 100 for k in range(160)]
            + [(5 * math.pi / 6 + 2 * math.pi * k) / 100 for k in range(159)]
        )
        self.assertEqual(report["total_found"], 319)
        for point, x in zip(report["points"], expected):
            self.assertAlmostEqual(point["x"], x, delta=1e-9)
        fast = ParametricShape("a", lambda u: u, lambda u: math.sin(200 * u), 0, 2)
        slow = ParametricShape("b", lambda u: u, lambda u: math.sin(150 * u), 0, 2)
        both = find_object_intersections(fast, slow, max_results=1000)
        self.assertEqual(both["notes"], [CURVE_PAIR_SAMPLING_NOTE])
        # sin(200 x) = sin(150 x) at x = 2 pi k / 50 and x = pi (2 k + 1) / 350
        expected = sorted([2 * math.pi * k / 50 for k in range(16)] + [math.pi * (2 * k + 1) / 350 for k in range(111)])
        self.assertEqual(both["total_found"], 127)
        for point, x in zip(both["points"], expected):
            self.assertAlmostEqual(point["x"], x, delta=1e-9)

    def test_large_parameter_ranges_stay_fast(self) -> None:
        start = time.perf_counter()
        sine = ParametricShape("a", lambda u: u, math.sin, -1000, 1000)
        cosine = ParametricShape("b", lambda u: u, math.cos, -1000, 1000)
        report = find_object_intersections(sine, cosine, max_results=1000)
        self.assertEqual(report["notes"], [CURVE_PAIR_SAMPLING_NOTE])
        # sin x = cos x at x = pi/4 + k pi
        expected = [math.pi / 4 + k * math.pi for k in range(-318, 319)]
        self.assertEqual(report["total_found"], len(expected))
        for point, x in zip(report["points"], expected):
            self.assertAlmostEqual(point["x"], x, delta=1e-9 * abs(x))
        self.assertLess(time.perf_counter() - start, 10.0)


if __name__ == "__main__":
    unittest.main()

    def test_finished_search_always_carries_the_sampling_note(self) -> None:
        # Sampling cannot guarantee every crossing, so a finished search always says so
        report = find_object_intersections(
            ParametricShape("a", math.cos, math.sin, 0, 2 * math.pi),
            ParametricShape("b", lambda u: 1 + math.cos(u), math.sin, 0, 2 * math.pi),
        )
        self.assertEqual(report["count"], 2)
        self.assertEqual(report["notes"], [CURVE_PAIR_SAMPLING_NOTE])
