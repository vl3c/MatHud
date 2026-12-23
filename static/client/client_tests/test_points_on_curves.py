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
        self.assertEqual(self.follower.records[0].params["parameter"], "a + 1.570796327")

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
