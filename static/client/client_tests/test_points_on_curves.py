"""Points that stay on a curve (create_point_on_curve): they follow it and slide along it."""

from __future__ import annotations

import math
from typing import Any

from .test_construction_following import _FollowingCase


class TestPointsOnCurves(_FollowingCase):
    def put(self, curve: str, parameter: Any, name: str = "P") -> str:
        return self.ok("create_point_on_curve", curve_name=curve, parameter=parameter, name=name)

    def add_circle(self) -> None:
        self.ok("create_circle", center_x=0, center_y=0, radius=5, name="c1")

    def assert_follows(self, name: str = "P") -> None:
        self.assertIsNotNone(self.follower.record_placing(self.point(name)))

    def test_on_a_circle_that_moves_and_grows(self) -> None:
        self.add_circle()
        self.assertIn("P (0, 5) is the point on c1 at angle = 1.5708.", self.put("c1", "pi/2"))
        self.move("c1", 1, 2)
        self.assert_at("P", 1, 7)
        self.circle("c1").radius = 2
        self.follower.settle()
        self.assert_at("P", 1, 4)

    def test_a_slider_moves_it_along_the_curve(self) -> None:
        self.set("a", 0)
        self.add_circle()
        self.put("c1", "a")
        self.ok("construct_midpoint", p1_name="P", p2_name="A", name="M")
        self.set("a", math.pi)
        self.assert_at("P", -5, 0)
        self.assert_at("M", -2.5, 0)
        self.managers.parameter_manager.apply_live_value("a", math.pi / 2)
        self.assert_at("P", 0, 5)

    def test_moved_by_itself_it_slides_to_the_nearest_place(self) -> None:
        self.add_circle()
        self.put("c1", 0)
        result = self.move("P", 1, 6)
        self.assert_at("P", 5 / math.sqrt(2), 5 / math.sqrt(2))
        self.assertIn("P slid along its curve and is now the point on c1 at angle = 0.785398.", result)
        self.ok("update_point", point_name="P", new_x=0, new_y=-9)
        self.assert_at("P", 0, -5)
        self.canvas.undo()
        self.assert_at("P", 5 / math.sqrt(2), 5 / math.sqrt(2))
        self.assert_follows()

    def test_a_point_a_slider_places_is_free_once_it_is_moved(self) -> None:
        self.set("a", 0)
        self.add_circle()
        self.put("c1", "a")
        self.assertIn("P no longer follows as the point on c1 at angle = a", self.move("P", 1, 1))
        self.assert_at("P", 6, 1)

    def test_on_a_function_it_keeps_the_new_x(self) -> None:
        self.ok("draw_function", name="f", function_string="x^2", left_bound=-3, right_bound=3)
        self.put("f", 1)
        self.ok("update_point", point_name="P", new_x=2)
        self.assert_at("P", 2, 4)
        self.move("P", -1, 50)
        self.assert_at("P", 1, 1)
        self.move("P", 50, 0)  # to the end of the function's range
        self.assert_at("P", 3, 9)
        self.ok("draw_function", name="f", function_string="ln(x)")
        self.assert_at("P", 3, math.log(3))
        self.assertIn("f has no value at x = -1", self.move("P", -4, 0))
        self.assert_at("P", 3, math.log(3))

    def test_a_function_that_leaves_it_hides_it(self) -> None:
        self.set("a", 0)
        self.ok("draw_function", name="f", function_string="sqrt(x - a)")
        self.put("f", 4)
        self.set("a", 5)
        self.assertTrue(self.point("P").undefined)
        self.set("a", 3)
        self.assertFalse(self.point("P").undefined)
        self.assert_at("P", 4, 1)

    def test_on_a_side_of_a_polygon(self) -> None:
        self.assertIn("name one of its sides, such as AB", self.refused_place("ABC", 0.5))
        self.put("AB", 0.25)
        self.assert_at("P", 1.5, 0)
        self.move("ABC", 0, 2)
        self.assert_at("P", 1.5, 2)
        self.move("P", 40, 3)
        self.assert_at("P", 6, 2)
        self.assertIn("no point at t = 1.5", self.refused_place("AB", 1.5))

    def test_a_segment_runs_from_the_end_that_is_named_first(self) -> None:
        self.put("BA", 0.25)
        self.assert_at("P", 4.5, 0)
        self.put("AB", 0.25)
        self.assert_at("P", 1.5, 0)
        self.assertEqual(len(self.follower.records), 1)

    def refused_place(self, curve: str, parameter: Any) -> str:
        return self.refused("create_point_on_curve", curve_name=curve, parameter=parameter, name="Q")

    def test_on_an_arc_it_stops_at_the_ends(self) -> None:
        self.add_circle()
        self.canvas.create_point(5, 0, name="K", extra_graphics=False)
        self.canvas.create_point(0, 5, name="L", extra_graphics=False)
        arc = self.managers.arc_manager.create_circle_arc(point1_name="K", point2_name="L", circle_name="c1").name
        self.put(arc, "pi/4")
        self.move("P", -20, 0)
        self.assert_at("P", 0, 5)
        self.move("P", 0, -20)
        self.assert_at("P", 5, 0)
        self.assertIn("the arc runs from angle 0 to 1.5708", self.refused_place(arc, 3))

    def test_on_ellipses_parametric_and_polar_curves(self) -> None:
        self.ok("create_ellipse", center_x=1, center_y=0, radius_x=4, radius_y=2, rotation_angle=90, name="e1")
        ellipse = self.managers.drawables.Ellipses[-1].name
        self.put(ellipse, 0, "S")
        self.assert_at("S", 1, 4)
        self.ok("draw_parametric_function", name="p", x_expression="t", y_expression="t^2", t_min=0, t_max=3)
        self.put("p", 2, "F")
        self.move("F", -5, -30)
        self.assert_at("F", 0, 0)
        self.ok("draw_polar_function", name="r", r_expression="2", theta_min=0, theta_max=3.2)
        self.put("r", "pi/2", "G")
        self.assert_at("G", 0, 2)

    def test_a_figure_that_moves_as_a_whole_takes_a_slider_point_with_it(self) -> None:
        self.set("a", 1)
        self.ok("draw_function", name="f", function_string="x^2", left_bound=None, right_bound=None)
        self.put("f", "a")
        self.run_batch(*(("translate_object", {"name": name, "x_offset": 2, "y_offset": 1}) for name in "fP"))
        self.assert_at("P", 3, 2)
        self.set("a", 2)
        self.assert_at("P", 4, 5)

    def test_a_slider_point_turned_with_its_circle(self) -> None:
        self.set("a", 6)
        self.add_circle()
        self.put("c1", "a")
        place = self.point("P")
        self.move("P", -place.y - place.x, place.x - place.y)  # a quarter turn
        self.assertEqual(self.follower.records[0].params["parameter"], "a + pi/2")

    def test_the_name_of_a_point_on_the_curve_moves_that_point(self) -> None:
        self.set("a", 0)
        self.add_circle()
        self.put("c1", 0)
        self.put("c1", "a + pi")
        self.assert_at("P", -5, 0)
        self.assertEqual(len(self.follower.records), 1)
        self.canvas.undo()
        self.assert_at("P", 5, 0)
        self.put("c1", 0, "Q")  # another name: another point, though in the same place
        self.assertEqual(len(self.follower.records), 2)
        self.move("Q", -10, 1)
        self.assert_at("P", 5, 0)

    def test_saved_and_restored(self) -> None:
        self.set("a", 0.5)
        self.add_circle()
        self.put("c1", 1.25)
        self.put("AB", "a", "Q")
        before = self.state()
        self.reload()
        self.assertEqual(self.state(), before)
        self.set("a", 1)
        self.assert_at("Q", 6, 0)
        self.move("c1", 1, 0)
        self.assert_at("P", 1 + 5 * math.cos(1.25), 5 * math.sin(1.25))

    def test_a_deleted_curve_frees_it(self) -> None:
        self.add_circle()
        self.put("c1", 0)
        self.assertIn("c1 was deleted", self.ok("delete_object", name="c1", object_type="circle"))
        self.move("P", 1, 1)
        self.assert_at("P", 6, 1)

    def test_refusals_say_what_to_do(self) -> None:
        self.assertIn("Curve 'zz' not found", self.refused_place("zz", 1))
        self.add_circle()
        self.assertIn("Create the parameter first", self.refused_place("c1", "b"))
        self.put("c1", 0)
        self.assertIn("give both new_x and new_y", self.refused("update_point", point_name="P", new_x=1))

    def test_a_point_that_passes_marked_intersections_leaves_the_marks(self) -> None:
        self.add_circle()
        self.canvas.create_segment(0, -6, 0, 6, name="KL", extra_graphics=False)
        result = self.run_single("find_intersections", object_names=["c1", "KL"], place_points=True)
        marks = result["point_names"]
        before = [(self.point(name).x, self.point(name).y) for name in marks]
        self.put("c1", 0)
        for x, y in ((0, -5), (-5, 0), (0, 5), (0, -5)):
            self.ok("update_point", point_name="P", new_x=x, new_y=y)
            self.assertEqual([(self.point(name).x, self.point(name).y) for name in marks], before)
        self.ok("delete_object", name=marks[1], object_type="point")
        self.ok("update_point", point_name="P", new_x=0, new_y=5)
        self.ok("update_point", point_name="P", new_x=0, new_y=-5)
        self.assertEqual((self.point(marks[0]).x, self.point(marks[0]).y), before[0])

    def test_a_secant_through_it_keeps_its_other_point(self) -> None:
        self.set("a", 1)
        self.add_circle()
        self.put("c1", "a")
        place = self.point("P")
        self.canvas.create_segment(place.x, place.y, 1, 1, name="PS", extra_graphics=False)
        result = self.run_single("find_intersections", object_names=["PS", "c1"], place_points=True, extend_lines=True)
        [other] = result["created_point_names"]
        for value in (2, 4, 6, 3.5):
            self.set("a", value)
            self.assertGreater(math.hypot(self.point(other).x - place.x, self.point(other).y - place.y), 1)
            self.assertAlmostEqual(math.hypot(self.point(other).x, self.point(other).y), 5)

    def test_a_secant_that_becomes_upright_keeps_its_other_point_off_it(self) -> None:
        self.set("a", -0.5)
        self.ok("draw_function", name="f", function_string="x^2")
        self.put("f", "a")
        self.canvas.create_segment(-0.5, 0.25, 0.13, 3.65, name="PK", extra_graphics=False)
        result = self.run_single("find_intersections", object_names=["f", "PK"], place_points=True, extend_lines=True)
        [other] = [name for name in result["point_names"] if name != "P"]
        for value in (-0.3, -0.07, 0.03, 0.08, 0.13, 0.18, 0.33):
            self.managers.parameter_manager.apply_live_value("a", value)
        self.assert_at("P", 0.33, 0.33**2)
        self.assertAlmostEqual(self.point(other).x, (0.33 * 0.13 - 3.65) / (0.33 - 0.13), 6)

    def test_on_a_vector_and_a_piecewise_function(self) -> None:
        self.ok("create_vector", origin_x=20, origin_y=20, tip_x=24, tip_y=22, name="UV")
        self.put("UV", 0.25)
        self.assert_at("P", 21, 20.5)
        self.move("V", 0, 2)
        self.assert_at("P", 21, 21)
        pieces = [
            {"expression": "-x", "left": None, "right": 0, "left_inclusive": False, "right_inclusive": False},
            {"expression": "x^2", "left": 0, "right": None, "left_inclusive": True, "right_inclusive": False},
        ]
        self.ok("draw_piecewise_function", pieces=pieces, name="g")
        self.put("g", 2, name="Q")
        self.assert_at("Q", 2, 4)
        self.ok("update_point", point_name="Q", new_x=-3)
        self.assert_at("Q", -3, 3)
        self.assertIn("give new_x, which decides where it goes", self.refused("update_point", point_name="Q", new_y=8))

    def test_a_free_point_is_attached(self) -> None:
        self.add_circle()
        self.canvas.create_point(1, 1, name="P", extra_graphics=False)
        self.assertIn("P (0, 5) is now the point on c1", self.put("c1", "pi/2"))
        self.assertEqual([point.name for point in self.canvas.get_drawables_by_class_name("Point")].count("P"), 1)
        self.move("c1", 1, 0)
        self.assert_at("P", 1, 5)
        self.canvas.undo()
        self.canvas.undo()
        self.assert_at("P", 1, 1)

    def test_attaching_a_point_that_others_are_built_on(self) -> None:
        self.ok("construct_midpoint", segment_name="AB", name="M")
        self.add_circle()
        self.assertIn("move it there with translate_object", self.refused_name("c1", "B"))
        self.move("B", -1, 0)
        self.put("c1", 0, "B")  # settled before the midpoint, which was constructed first
        self.move("c1", 2, 0)  # with its centre A
        self.assert_at("B", 7, 0)
        self.assert_at("M", 4.5, 0)
        self.assertIn("M is the midpoint of A and B already", self.refused_name("c1", "M"))
        self.assertIn("'AC' is built on A", self.refused_name("AC", "A"))

    def refused_name(self, curve: str, name: str) -> str:
        return self.refused("create_point_on_curve", curve_name=curve, parameter=0, name=name)

    def test_a_triangle_with_corners_on_a_circle_keeps_its_shape_when_moved(self) -> None:
        self.add_circle()
        for name, angle in (("P", 0), ("Q", 2), ("S", 4)):
            self.put("c1", angle, name)
        places = [self.point(name) for name in "PQS"]
        vertices = [{"x": point.x, "y": point.y} for point in places]
        self.ok("create_polygon", vertices=vertices, polygon_type="triangle", name="PQS")
        self.assertIn("no longer follows", self.move("PQS", 0, 2))
        for point, was in zip(places, vertices):
            self.assertAlmostEqual(point.x, was["x"])
            self.assertAlmostEqual(point.y, was["y"] + 2)

    def test_a_slider_point_reflected_with_its_ellipse(self) -> None:
        self.set("a", 0.5)
        self.ok("create_ellipse", center_x=2, center_y=1, radius_x=4, radius_y=2, rotation_angle=30, name="e1")
        ellipse = self.managers.drawables.Ellipses[-1]
        self.put(ellipse.name, "a")
        x, y = self.point("P").x, self.point("P").y
        self.run_batch(*(("reflect_object", {"name": name, "axis": "y_axis"}) for name in (ellipse.name, "P")))
        self.assert_at("P", -x, y)
        self.assert_follows()

    def test_given_a_new_place_after_a_move_in_the_same_batch(self) -> None:
        self.add_circle()
        self.put("c1", 0)
        self.run_batch(
            ("update_point", {"point_name": "P", "new_x": 0, "new_y": 5}),
            ("create_point_on_curve", {"curve_name": "c1", "parameter": "pi", "name": "P"}),
            ("translate_object", {"name": "c1", "x_offset": 1, "y_offset": 0}),
        )
        self.assert_at("P", -4, 0)

    def test_a_move_across_the_curve_that_changes_nothing_says_so(self) -> None:
        self.add_circle()
        self.put("c1", 0)
        result = self.move("P", 2, 0)
        self.assertIn("P stays where it was on its curve.", result)
        self.assertNotIn("Moved along", result)
