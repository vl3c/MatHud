"""Placed intersections, tangents and normals follow the objects they were found on."""

from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple

from .test_construction_following import _FollowingCase


class _CurveCase(_FollowingCase):
    def draw(self, name: str, expression: str, left: Optional[float] = -10, right: Optional[float] = 10) -> None:
        self.ok("draw_function", name=name, function_string=expression, left_bound=left, right_bound=right)

    def meet(self, first: str, second: str, **args: Any) -> List[str]:
        """Place points where two objects meet; their names, from left to right."""
        result = self.run_single("find_intersections", object_names=[first, second], place_points=True, **args)
        self.assertIsInstance(result, dict, result)
        self.note = str(result.get("note", ""))
        names: List[str] = result.get("point_names", [])
        return names

    def places(self, names: List[str]) -> List[Any]:
        return [None if point.undefined else (round(point.x, 6), round(point.y, 6)) for point in map(self.point, names)]

    def assert_hidden(self, *names: str) -> None:
        self.assertEqual([self.point(name).undefined for name in names], [True] * len(names))

    def slide(self, name: str, value: float, steps: int = 40) -> None:
        """Drag the slider, frame by frame, and let it go."""
        parameters = self.managers.parameter_manager
        start = parameters.get_parameter(name).value
        parameters.begin_live_change(name)
        for step in range(1, steps + 1):
            parameters.apply_live_value(name, start + (value - start) * step / steps)
        parameters.settle([name])


class TestIntersectionsFollow(_CurveCase):
    def test_two_segments(self) -> None:
        self.canvas.create_segment(0, 2, 6, 2, name="DE", extra_graphics=False)
        [first, second] = self.meet("DE", "ABC")
        self.assertIn("follow DE and ABC", self.note)
        self.assert_at(first, 1, 2)
        self.assert_at(second, 4, 2)
        result = self.move("C", 2, 0)  # now C(4, 4)
        self.assert_at(first, 2, 2)
        self.assert_at(second, 5, 2)
        self.assertIn(f"Moved along: {first} (2, 2), {second} (5, 2).", result)

    def test_past_the_end_of_a_segment_and_back(self) -> None:
        self.canvas.create_segment(3, -1, 3, 1, name="DE", extra_graphics=False)
        [crossing] = self.meet("AB", "DE")
        self.assertIn("beyond the end of a segment", self.move("E", 0, -1.5))
        self.assert_hidden(crossing)
        self.assertIn("shown again", self.move("E", 0, 3))
        self.assert_at(crossing, 3, 0)

    def test_extended_lines_have_no_end(self) -> None:
        self.canvas.create_segment(3, -3, 3, -1, name="DE", extra_graphics=False)
        self.assertEqual(self.meet("AB", "DE"), [])
        [crossing] = self.meet("AB", "DE", extend_lines=True)
        self.move("D", 20, 0)
        self.move("E", 20, 0)
        self.assert_at(crossing, 23, 0)
        record = self.follower.record_placing(self.point(crossing))
        self.assertIn("intersection of the line AB and the line DE", self.move(crossing, 1, 1))
        self.assertNotIn(record, self.follower.records)

    def test_both_points_of_a_line_and_a_circle_keep_their_side(self) -> None:
        self.ok("create_circle", center_x=3, center_y=0, radius=2, name="c1")
        [left, right] = self.meet("AB", "c1")
        self.move("c1", 0, 1)
        half = math.sqrt(3)
        self.assert_at(left, 3 - half, 0)
        self.assert_at(right, 3 + half, 0)
        self.assertIn("do not meet", self.move("c1", 0, 4))
        self.assert_hidden(left, right)
        self.move("c1", 0, -5)
        self.assert_at(left, 1, 0)
        self.assert_at(right, 5, 0)

    def test_two_circles(self) -> None:
        self.ok("create_circle", center_x=0, center_y=8, radius=5, name="c1")
        self.ok("create_circle", center_x=6, center_y=8, radius=5, name="c2")
        [below, above] = self.meet("c1", "c2")
        self.move("c2", 2, 0)
        self.assert_at(below, 4, 5)
        self.assert_at(above, 4, 11)

    def test_an_arc_ends(self) -> None:
        self.ok("create_circle", center_x=0, center_y=0, radius=5, name="c1")
        for name, x, y in (("P", 5, 0), ("Q", 0, 5), ("S", 0, 1), ("T", 9, 1)):
            self.canvas.create_point(x, y, name=name, extra_graphics=False)
        arc = self.managers.arc_manager.create_circle_arc(point1_name="P", point2_name="Q", circle_name="c1")
        self.canvas.create_segment(0, 1, 9, 1, name="ST", extra_graphics=False)
        [crossing] = self.meet(arc.name, "ST")
        self.assert_at(crossing, math.sqrt(24), 1)
        self.move("c1", 0, -2)  # the arc's ends go with it
        self.assert_at(crossing, 4, 1)
        self.move("c1", 0, 3)
        self.assert_at(crossing, 5, 1)
        self.move("c1", 0, 0.5)
        self.assert_hidden(crossing)

    def test_ellipse_and_circle(self) -> None:
        self.ok("create_ellipse", center_x=0, center_y=0, radius_x=5, radius_y=2, rotation_angle=0, name="e1")
        self.ok("create_circle", center_x=0, center_y=0, radius=3, name="c1")
        names = self.meet("e1", "c1")
        self.assertEqual(len(names), 4)
        self.move("c1", 0.5, 0.25)
        circle = self.circle("c1")
        for name in names:
            point = self.point(name)
            self.assertAlmostEqual(math.hypot(point.x - circle.center.x, point.y - circle.center.y), 3, places=8)
        self.assertEqual(len({(round(self.point(name).x, 6), round(self.point(name).y, 6)) for name in names}), 4)

    def test_functions_follow_a_slider(self) -> None:
        self.set("a", 1)
        self.draw("f", "x^2")
        self.draw("g", "a")
        [left, right] = self.meet("f", "g")
        self.set("a", 4)
        self.assert_at(left, -2, 4)
        self.assert_at(right, 2, 4)
        self.set("a", -1)
        self.assert_hidden(left, right)
        self.set("a", 9)
        self.assert_at(left, -3, 9)
        self.assert_at(right, 3, 9)

    def test_a_dragged_slider_gives_the_same_points(self) -> None:
        self.set("a", 1)
        self.draw("f", "(x - a)^2")
        self.draw("g", "a")
        [left, right] = self.meet("f", "g")
        for value in (4, -2, 1):
            self.slide("a", value)
            if value < 0:
                self.assert_hidden(left, right)
                continue
            half = math.sqrt(value)
            self.assert_at(left, value - half, value)
            self.assert_at(right, value + half, value)

    def test_while_the_slider_moves_the_points_do_too(self) -> None:
        self.set("a", 1)
        self.draw("f", "x^2")
        self.draw("g", "a")
        self.meet("f", "g")
        self.managers.parameter_manager.begin_live_change("a")
        for step in range(1, 11):
            self.managers.parameter_manager.apply_live_value("a", 1 + 0.3 * step)
            places = sorted((point.x, point.y) for point in self.canvas.get_drawables_by_class_name("Point"))[:1]
            self.assertAlmostEqual(places[0][0], -math.sqrt(1 + 0.3 * step), places=8)
        self.assertEqual(self.follower.take_notes(), [])

    def test_a_function_drawn_anew_under_its_name(self) -> None:
        self.draw("f", "x^2")
        self.move("A", -1, 0)
        [crossing] = self.meet("AB", "f")
        self.draw("f", "x - 5")
        self.assert_at(crossing, 5, 0)

    def test_a_wave_keeps_each_point_on_its_own_branch(self) -> None:
        self.set("a", 0)
        self.draw("f", "sin(x + a)")
        self.draw("g", "0.5")
        names = self.meet("f", "g")
        before = [self.point(name).x for name in names]
        self.slide("a", 2)
        for name, x in list(zip(names, before))[2:]:
            self.assertAlmostEqual(self.point(name).x, x - 2, places=8)

    def test_an_animation_that_starts_over_starts_at_the_same_places(self) -> None:
        self.ok("set_parameter", name="a", value=0, min=0, max=6.28)
        self.draw("f", "sin(x - a)")
        self.draw("g", "0.5*x")
        names = self.meet("f", "g")
        before = [self.point(name).x for name in names]
        parameters = self.managers.parameter_manager
        parameters.begin_live_change("a")
        for _ in range(2):
            for step in range(41):
                parameters.apply_live_value("a", 6.28 * step / 40)
        parameters.apply_live_value("a", 0)
        parameters.settle(["a"])
        self.assertEqual([self.point(name).undefined for name in names], [False] * 3)
        for name, x in zip(names, before):
            self.assertAlmostEqual(self.point(name).x, x, places=8)

    def test_when_some_vanish_the_others_stay_with_their_own(self) -> None:
        self.set("a", 1)
        self.draw("f", "x*sin(x)")
        self.draw("g", "a")
        names = self.meet("f", "g")
        self.assertEqual(len(names), 8)
        before = [self.point(name).x for name in names]
        self.set("a", 2)
        self.assert_hidden(*names[2:6])
        for index in (0, 1, 6, 7):
            self.assertAlmostEqual(self.point(names[index]).x, before[index], delta=0.2)
        self.reload()
        self.assert_hidden(*names[2:6])
        self.set("a", 1)
        for name, x in zip(names, before):
            self.assertAlmostEqual(self.point(name).x, x, places=8)

    def test_from_one_side_of_a_polygon_to_the_next(self) -> None:
        self.canvas.create_segment(1, -1, 1, 5, name="DE", extra_graphics=False)
        [below, above] = self.meet("ABC", "DE")
        self.assertIn("follow ABC and DE", self.note)
        self.assert_at(above, 1, 2)
        self.move("DE", 2, 0)
        self.assert_at(below, 3, 0)
        self.assert_at(above, 3, 3)
        self.assertIn("ABC was deleted", self.ok("delete_object", name="ABC", object_type="polygon"))
        self.assertEqual(self.follower.records, [])

    def test_closed_figures_that_part_and_meet_again(self) -> None:
        self.ok("create_circle", center_x=2, center_y=-3, radius=2, name="c1")
        names = self.meet("c1", "ABC")
        before = self.places(names)
        self.move("c1", 0, 0.5)
        self.move("c1", 0, -5)
        self.assertEqual(self.places(names), [None] * len(names))
        self.move("c1", 0, 4.5)
        self.assertEqual(self.places(names), before)

    def test_a_radius_dragged_until_the_figures_part_and_back(self) -> None:
        self.set("a", 3)
        self.ok("create_circle", center_x=0, center_y=0, radius="a")
        circle = self.managers.drawables.Circles[-1].name
        self.ok("create_ellipse", center_x=1, center_y=1, radius_x=4, radius_y=2, name="e1")
        names = self.meet(circle, self.managers.drawables.Ellipses[-1].name)
        self.assertEqual(len(names), 4)
        before = self.places(names)
        self.slide("a", 8)
        self.assertEqual(self.places(names), [None] * 4)
        self.slide("a", 3)
        self.assertEqual(self.places(names), before)

    def test_a_wave_turned_over_and_back(self) -> None:
        self.set("a", 1)
        self.draw("f", "a*sin(x)")
        self.draw("g", "0.5")
        names = self.meet("f", "g")
        before = self.places(names)
        for value in (-1, 1, -1, 1):
            self.slide("a", value)
        self.assertEqual(self.places(names), before)

    def test_a_parabola_turned_upside_down(self) -> None:
        self.set("a", 1)
        self.draw("f", "a*(x-1)*(x-5)")
        names = self.meet("f", "AB")
        for value in (-1, 1, 0, -1):
            self.set("a", value)
            self.assertEqual(self.places(names), [(1, 0), (5, 0)] if value else [None, None])
        self.slide("a", 1)
        self.assertEqual(self.places(names), [(1, 0), (5, 0)])
        self.assertIn("they lie on each other", str(self.set("a", 0)))

    def test_a_slider_let_go_where_a_point_comes_back(self) -> None:
        self.set("a", 2)
        self.draw("f", "x^2 + a*x + 1", None, None)
        self.draw("g", "0", None, None)
        [name] = self.meet("f", "g")
        self.slide("a", 1.5, 5)
        self.assert_hidden(name)
        self.slide("a", 2, 5)
        self.assert_at(name, -1, 0)
        self.set("a", -1)
        self.draw("h", "a*x^2 - 4*x", None, None)
        self.draw("k", "x", None, None)
        left = self.meet("h", "k")[0]
        self.slide("a", 3)
        self.assert_at(left, 5 / 3, 5 / 3)

    def test_dragged_beside_a_pole(self) -> None:
        self.set("a", 3)
        self.draw("f", "1/(x-a)", None, None)
        self.draw("g", "a*x + 1", None, None)
        [left, right] = self.meet("f", "g")
        parameters = self.managers.parameter_manager
        parameters.begin_live_change("a")
        for step in range(1, 11):
            parameters.apply_live_value("a", 3 + step / 10)
            self.assertLess(self.point(left).x, 0)
            self.assertGreater(self.point(right).x, 3 + step / 10)
        parameters.settle(["a"])

    def test_drawn_anew_touching_and_crossing(self) -> None:
        self.draw("f", "4 - x^2")
        self.draw("g", "abs(x)")
        [left, right] = self.meet("f", "g")
        self.draw("f", "x^2")
        self.assert_at(left, -1, 1)
        self.assert_at(right, 1, 1)

    def test_closed_figures_that_touched_on_the_way(self) -> None:
        self.ok("create_circle", center_x=-2, center_y=3, radius=4, name="c1")
        self.ok("create_ellipse", center_x=0, center_y=1, radius_x=4, radius_y=3, name="e1")
        drawables = self.canvas.drawable_manager.drawables
        circle, ellipse = drawables.Circles[-1].name, drawables.Ellipses[-1].name
        names = self.meet(circle, ellipse)
        for name, x, y in ((ellipse, -2, 1), (circle, 0, -2), (ellipse, 1, -1)):
            self.move(name, x, y)
        self.assertEqual([self.point(name).undefined for name in names], [False, False])
        self.assertNotEqual(*self.places(names))

    def test_beside_the_edge_of_a_logarithm(self) -> None:
        self.set("a", 0.5)
        self.draw("f", "x^2 - 2*x - 3", None, None)
        self.draw("g", "ln(x) + a", None, None)
        left = self.meet("f", "g")[0]
        self.set("a", 1)
        x = self.point(left).x
        self.assertAlmostEqual(math.log(x) + 1, x**2 - 2 * x - 3, places=6)

    def test_a_cubic_shifted_past_its_roots(self) -> None:
        self.draw("f", "x^3 - x", None, None)
        self.canvas.create_segment(-9, -5, 9, -5, name="DE", extra_graphics=False)
        self.move("f", 0, -5)
        names = self.meet("f", "DE")
        for offset, places in ((2, [1, 2, 3]), (-4, [-3, -2, -1]), (2, [-1, 0, 1])):
            self.move("f", offset, 0)
            self.assertEqual(self.places(names), [(x, -5) for x in places])

    def test_a_drawing_moved_as_a_whole(self) -> None:
        self.ok("create_circle", center_x=2, center_y=1, radius=2.2, name="c1")
        names = self.meet("c1", "ABC")
        self.assertGreater(len(names), 3)
        for tool, args, motion in (
            ("translate_object", {"x_offset": 10, "y_offset": 0}, lambda x, y: (x + 10, y)),
            ("rotate_object", {"angle": 90, "center_x": 0, "center_y": 0}, lambda x, y: (-y, x)),
            ("reflect_object", {"axis": "y_axis"}, lambda x, y: (-x, y)),
        ):
            expected = [motion(self.point(name).x, self.point(name).y) for name in names]
            for name in ("c1", "ABC"):
                self.ok(tool, name=name, **args)
            for name, place in zip(names, expected):
                self.assert_at(name, *place)

    def test_a_wave_and_its_line_moved_as_a_whole(self) -> None:
        self.draw("f", "sin(x)")
        self.draw("g", "0.5")
        names = self.meet("f", "g")
        before = [self.point(name).x for name in names]
        self.run_batch(
            ("translate_object", {"name": "f", "x_offset": 5, "y_offset": 0}),
            ("translate_object", {"name": "g", "x_offset": 5, "y_offset": 0}),
        )
        for name, x in zip(names, before):
            self.assertAlmostEqual(self.point(name).x, x + 5, places=7)

    def test_a_slider_that_rests_on_the_way(self) -> None:
        self.set("a", 1)
        self.draw("f", "sin(a*x)")
        self.draw("g", "0")
        names = self.meet("f", "g")
        before = self.places(names)
        self.slide("a", 0.1)
        self.assertIn(None, self.places(names))
        self.slide("a", 1)
        self.assertEqual(self.places(names), before)

    def test_a_segment_turned_back_to_front(self) -> None:
        self.canvas.create_segment(-3, 2, 3, 2, name="DE", extra_graphics=False)
        self.draw("f", "x^2")
        names = self.meet("f", "DE")
        before = self.places(names)
        self.ok("rotate_object", name="DE", angle=180)
        self.assertEqual(self.places(names), before)
        self.ok("reflect_object", name="DE", axis="y_axis")
        self.assertEqual(self.places(names), before)

    def test_moved_straight_up_a_point_leaves_its_intersection(self) -> None:
        self.draw("f", "x^2")
        self.draw("g", "x + 6")
        [left, right] = self.meet("f", "g")
        self.assertIn(f"{left} no longer follows", self.move(left, 0, 3))
        self.assert_at(left, -2, 7)
        self.assertEqual(len(self.follower.records), 1)

    def test_a_hidden_point_saved_beside_one_that_moved_past_it(self) -> None:
        self.draw("f", "x^3 - 3*x")
        self.draw("g", "1")
        names = self.meet("f", "g")
        before = self.places(names)
        self.move("f", -2, -2)
        self.assertIn(None, self.places(names))
        self.reload()
        self.move("f", 2, 2)
        self.assertEqual(self.places(names), before)

    def test_a_point_that_was_there_stays(self) -> None:
        self.draw("f", "x/2")
        names = self.meet("AB", "f")
        self.assertEqual(names, ["A"])
        self.assertIn("reused", self.note)
        self.move("B", 0, 5)
        self.assert_at("A", 0, 0)
        self.assertEqual(self.follower.records, [])

    def test_a_parametric_curve_is_not_followed_and_the_note_says_so(self) -> None:
        self.ok("draw_parametric_function", name="p1", x_expression="3 + cos(t)", y_expression="sin(t)")
        names = self.meet("AB", "p1")
        self.assertEqual(len(names), 2)
        self.assertIn("will not follow", self.note)
        self.assertEqual(self.follower.records, [])

    def test_undo_redo_save_and_load(self) -> None:
        self.set("a", 4)
        self.draw("f", "x^2 - a")
        [root] = self.meet("AB", "f")
        self.ok("create_circle", center_x=3, center_y=0, radius=2, name="c1")
        first = self.meet("AB", "c1")[0]
        placed = self.state()
        self.move("c1", 1, 0)
        self.set("a", 9)
        self.assert_at(root, 3, 0)
        self.assert_at(first, 2, 0)
        moved = self.state()
        for _ in range(2):
            self.canvas.undo()
        self.assertEqual(self.state()["Points"], placed["Points"])
        for _ in range(2):
            self.canvas.redo()
        self.assertEqual(self.state()["Constructions"], moved["Constructions"])
        self.reload()
        self.assertEqual(self.state()["Constructions"], moved["Constructions"])
        self.move("c1", 1, 0)
        self.assert_at(first, 3, 0)
        self.set("a", 16)
        self.assert_at(root, 4, 0)

    def test_without_one_of_the_objects_the_point_stays(self) -> None:
        self.draw("f", "x - 2")
        [crossing] = self.meet("AB", "f")
        self.assertIn(
            "no longer follows as the intersection of AB and f",
            self.ok("delete_object", name="f", object_type="function"),
        )
        self.assert_at(crossing, 2, 0)

    def test_reflected_as_a_whole_the_points_go_on_following(self) -> None:
        self.ok("create_circle", center_x=0, center_y=8, radius=5, name="c1")
        self.ok("create_circle", center_x=6, center_y=8, radius=5, name="c2")
        names = self.meet("c1", "c2")
        self.run_batch(*(("reflect_object", {"name": name, "axis": "y_axis"}) for name in ["c1", *names, "c2"]))
        self.assertEqual(len(self.follower.records), 2)
        self.assert_at(names[0], -3, 4)
        self.move("c2", -2, 0)
        self.assert_at(names[0], -4, 5)

    def test_hidden_points_moved_with_their_figure_stay_hidden(self) -> None:
        self.ok("create_circle", center_x=3, center_y=0, radius=2, name="c1")
        names = self.meet("AB", "c1")
        self.move("c1", 0, 5)
        self.run_batch(
            *(("translate_object", {"name": name, "x_offset": 1, "y_offset": 0}) for name in ["A", "B", "c1", *names])
        )
        self.assert_hidden(*names)
        self.move("c1", 0, -5)
        self.assert_at(names[0], 2, 0)


class TestIntersectionsBesidePointsThatStay(_CurveCase):
    """A point that was at one intersection before keeps it, and the new point marks the other."""

    def test_a_line_turned_about_a_point_of_a_parabola(self) -> None:
        self.canvas.create_point(0, 0, name="O", extra_graphics=False)
        self.set("m", 1)
        self.draw("f", "x^2", None, None)
        self.draw("g", "m*x", None, None)
        [name] = [name for name in self.meet("f", "g") if self.point(name).x > 0]
        for value in (-1, 1, 2, 0, 2, -3, 0, -2):
            self.set("m", value)
            self.assert_at(name, value, value**2)
        for value in (2, -1.9, 1.7):  # the steps pass zero, or stop there
            self.slide("m", value)
            self.assert_at(name, value, value**2)

    def test_both_points_new(self) -> None:
        self.set("m", 1)
        self.draw("f", "x^2", None, None)
        self.draw("g", "m*x", None, None)
        [origin, other] = self.meet("f", "g")
        for value in (-1, 2, 0, -3):
            self.slide("m", value)
            self.assert_at(origin, 0, 0)
            self.assert_at(other, value, value**2)

    def test_a_line_drawn_anew(self) -> None:
        self.canvas.create_point(0, 0, name="O", extra_graphics=False)
        self.draw("f", "x^2")
        self.draw("g", "x")
        [name] = [name for name in self.meet("f", "g") if self.point(name).x > 0]
        for slope in (-1, 2, -3):
            self.draw("g", f"{slope}*x")
            self.assert_at(name, slope, slope**2)

    def test_a_secant_through_a_point_of_a_circle(self) -> None:
        self.canvas.create_point(5, 0, name="P", extra_graphics=False)
        self.canvas.create_point(2, 3, name="Q", extra_graphics=False)
        self.ok("create_circle", center_x=0, center_y=0, radius=5, name="k")
        self.canvas.create_segment(5, 0, 2, 3, name="PQ", extra_graphics=False)
        circle = self.canvas.drawable_manager.drawables.Circles[0].name
        [name] = [name for name in self.meet(circle, "PQ", extend_lines=True) if name != "P"]
        self.assert_at(name, 0, 5)
        self.move("Q", 4, -8)  # Q(6, -5): the other side of the tangent at P
        q = self.point("Q")
        dx, dy = q.x - 5, q.y
        way = -10 * dx / (dx**2 + dy**2)
        self.assert_at(name, 5 + way * dx, way * dy)

    def test_the_tangent_of_a_cubic_meets_it_again(self) -> None:
        self.set("a", 1)
        self.draw("f", "x^3")
        self.ok("draw_tangent_line", curve_name="f", parameter="a", length=60)
        tangent = self.follower.records[-1].live_outputs()
        line = next(s.name for s in self.canvas.drawable_manager.drawables.Segments if s.point1 in tangent)
        [again, contact] = self.meet("f", line)
        self.set("a", -1)
        self.assert_at(contact, -1, -1)
        self.assert_at(again, 2, 8)
        self.slide("a", 1)
        self.assert_at(contact, 1, 1)
        self.assert_at(again, -2, -8)

    def test_a_tangent_set_through_the_point_of_inflection(self) -> None:
        self.set("a", 1)
        self.draw("f", "x^3")
        self.ok("draw_tangent_line", curve_name="f", parameter="a", length=60)
        line = self.canvas.drawable_manager.drawables.Segments[-1].name
        [again, contact] = self.meet("f", line, extend_lines=True)
        for value in (0, -2):
            self.set("a", value)
        self.assert_at(contact, -2, -8)
        self.assert_at(again, 4, 64)

    def test_a_wave_that_was_flat_for_a_moment(self) -> None:
        self.set("a", 3)
        self.draw("f", "a*x*sin(x)", None, None)
        self.draw("g", "2", None, None)
        names = self.meet("f", "g")
        before = self.places(names)
        self.slide("a", -3)
        self.slide("a", 3)
        self.assertEqual(self.places(names), before)


class TestIntersectionsMarkedAgain(_CurveCase):
    """find_intersections called again for the same two objects."""

    def test_new_points_join_the_earlier_ones(self) -> None:
        self.set("a", -1)
        self.draw("f", "x^3 - a*x", None, None)
        self.draw("g", "0", None, None)
        [origin] = self.meet("f", "g")
        self.set("a", 4)
        left, middle, right = self.meet("g", "f")  # the objects named the other way round
        self.assertEqual(middle, origin)
        for value in (-1, 1, -2, 4):
            self.set("a", value)
            self.assert_at(origin, 0, 0)
            if value < 0:
                self.assert_hidden(left, right)
            else:
                self.assert_at(left, -math.sqrt(value), 0)
                self.assert_at(right, math.sqrt(value), 0)

    def test_after_zooming_out(self) -> None:
        self.draw("f", "sin(x)", None, None)
        self.draw("g", "0.5", None, None)
        few = self.meet("f", "g")
        self.ok("zoom", center_x=0, center_y=0, range_val=30, range_axis="x")
        many = self.meet("f", "g")
        self.assertGreater(len(many), len(few))
        self.assertTrue(set(few) < set(many))
        before = [self.point(name).x for name in many]
        self.move("g", 0, 0.2)
        shifts = [abs(self.point(name).x - x) for name, x in zip(many, before)]
        self.assertLess(max(shifts), 0.3)

    def test_nothing_new_on_steep_curves(self) -> None:
        self.draw("f", "10*x", None, None)
        self.draw("g", "x^3", None, None)
        names = self.meet("f", "g")
        self.assertEqual(self.meet("f", "g"), names)
        self.assertEqual(self.meet("g", "f"), names)

    def test_a_deleted_point_marked_again(self) -> None:
        self.draw("f", "x^2 - 4")
        self.draw("g", "0")
        [left, right] = self.meet("f", "g")
        self.ok("delete_object", name=right, object_type="point")
        again = [name for name in self.meet("f", "g") if name != left]
        self.move("f", 0, 3)
        self.assert_at(left, -1, 0)
        self.assert_at(again[0], 1, 0)


class TestTangentsFollow(_CurveCase):
    def ends(self, name: str) -> Tuple[Any, Any]:
        segment = self.managers.segment_manager.get_segment_by_name(name)
        self.assertIsNotNone(segment, name)
        return segment.point1, segment.point2

    def assert_line(self, name: str, middle: Tuple[float, float], slope: Optional[float]) -> None:
        """The segment is centred on the point of contact and has this slope (None: vertical)."""
        first, second = self.ends(name)
        self.assertAlmostEqual((first.x + second.x) / 2, middle[0], places=6)
        self.assertAlmostEqual((first.y + second.y) / 2, middle[1], places=6)
        if slope is None:
            self.assertAlmostEqual(first.x, second.x, places=6)
        else:
            self.assertAlmostEqual((second.y - first.y) / (second.x - first.x), slope, places=5)

    def test_the_tangent_slides_along_the_curve(self) -> None:
        self.set("a", 1)
        self.draw("f", "x^2")
        self.ok("draw_tangent_line", curve_name="f", parameter="a", name="PQ")
        self.assert_line("PQ", (1, 1), 2)
        result = self.set("a", -2)
        self.assert_line("PQ", (-2, 4), -4)
        self.assertEqual(result["used_by"], ["tangent line PQ"])
        self.slide("a", 1.5)
        self.assert_line("PQ", (1.5, 2.25), 3)

    def test_a_parameter_a_tangent_reads_cannot_be_deleted(self) -> None:
        self.set("a", 1)
        self.draw("f", "x^2")
        self.ok("draw_tangent_line", curve_name="f", parameter="a", name="PQ")
        self.assertIn("used by tangent line PQ", self.refused("delete_object", name="a", object_type="parameter"))

    def test_tangent_and_normal_follow_their_curve(self) -> None:
        self.set("a", 1)
        self.draw("f", "a*x^2")
        self.ok("draw_tangent_line", curve_name="f", parameter=1, name="PQ")
        self.ok("draw_normal_line", curve_name="f", parameter=1, name="RS")
        self.set("a", 2)
        self.assert_line("PQ", (1, 2), 4)
        self.assert_line("RS", (1, 2), -0.25)
        self.draw("f", "x^3")
        self.assert_line("PQ", (1, 1), 3)

    def test_round_a_circle_the_ends_never_swap(self) -> None:
        self.set("a", 0.1)
        self.ok("create_circle", center_x=0, center_y=0, radius=2, name="c1")
        self.ok("draw_tangent_line", curve_name="c1", parameter="a", name="PQ", length=2)
        first = self.ends("PQ")[0]
        for step in range(1, 63):
            before = first.x, first.y
            self.set("a", 0.1 + 0.1 * step)
            self.assertLess(math.hypot(first.x - before[0], first.y - before[1]), 0.3)

    def test_every_kind_of_curve(self) -> None:
        self.ok("create_circle", center_x=0, center_y=0, radius=2, name="c1")
        self.ok("create_ellipse", center_x=0, center_y=0, radius_x=5, radius_y=2, rotation_angle=0, name="e1")
        self.ok("draw_parametric_function", name="p1", x_expression="t", y_expression="t^2", t_min=-3, t_max=3)
        self.ok("draw_polar_function", name="r1", r_expression="2")
        for curve, name in (("c1", "PQ"), ("e1", "RS"), ("p1", "TU"), ("r1", "VW")):
            self.ok("draw_tangent_line", curve_name=curve, parameter=0, name=name)
        self.move("e1", 1, 3)
        self.move("p1", 1, 3)
        self.assert_line("RS", (6, 3), None)
        self.assert_line("TU", (1, 3), 0)
        self.assert_line("VW", (2, 0), None)

    def test_hidden_where_there_is_no_tangent(self) -> None:
        self.set("a", 1)
        self.draw("f", "abs(x)")
        self.ok("draw_tangent_line", curve_name="f", parameter="a", name="PQ")
        notes = self.set("a", 0)["constructions"]
        self.assertIn("has a corner at x=0", notes[0])
        self.assert_hidden("P", "Q")
        self.set("a", -1)
        self.assert_line("PQ", (-1, 1), -1)

    def test_shared_places_do_not_merge_points(self) -> None:
        self.draw("f", "x^2")
        self.ok("draw_tangent_line", curve_name="f", parameter=0, length=12, name="PQ")  # Q lies on B
        self.assertEqual(self.ends("PQ")[1].name, "Q")
        self.move("B", 0, 1)
        self.assert_line("PQ", (0, 0), 0)

    def test_the_same_tangent_twice(self) -> None:
        self.draw("f", "x^2")
        for _ in range(2):
            self.ok("draw_tangent_line", curve_name="f", parameter=1, name=None)
        self.assertEqual(len(self.follower.records), 1)

    def test_rotated_with_its_circle_it_goes_on_following(self) -> None:
        self.ok("create_circle", center_x=4, center_y=0, radius=2, name="c1")
        self.ok("draw_tangent_line", curve_name="c1", parameter=0, name="PQ")
        turn = {"angle": 90, "center_x": 0, "center_y": 0}
        self.run_batch(*(("rotate_object", {"name": name, **turn}) for name in ("P", "c1", "Q")))
        self.assert_line("PQ", (0, 6), 0)
        self.move("c1", 1, 0)
        self.assert_line("PQ", (1, 6), 0)

    def test_moved_with_its_curve_the_slider_goes_on_moving_it(self) -> None:
        self.set("a", 1)
        self.draw("f", "x^2")
        self.ok("draw_tangent_line", curve_name="f", parameter="a", name="PQ")
        self.run_batch(*(("translate_object", {"name": n, "x_offset": 2, "y_offset": 1}) for n in ("f", "PQ")))
        self.assert_line("PQ", (3, 2), 2)
        self.set("a", 0)
        self.assert_line("PQ", (2, 1), 0)

    def test_moved_by_itself_it_is_free(self) -> None:
        self.draw("f", "x^2")
        self.ok("draw_tangent_line", curve_name="f", parameter=1, name="PQ")
        self.assertIn("no longer follow as the tangent to f at x = 1", self.move("PQ", 0, 1))
        self.draw("f", "x^3")
        self.assert_line("PQ", (1, 2), 2)

    def test_saved_and_loaded(self) -> None:
        self.set("a", 0)
        self.draw("f", "x^2")
        self.ok("draw_tangent_line", curve_name="f", parameter="a", name="PQ")
        self.ok("draw_normal_line", curve_name="f", parameter=0, name="RS")
        before = self.state()["Constructions"]
        self.reload()
        self.assertEqual(self.state()["Constructions"], before)
        self.set("a", 1)
        self.assert_line("PQ", (1, 1), 2)
        self.draw("f", "x^2 + 3")
        self.assert_line("RS", (0, 3), None)

    def test_deleting_a_curve_frees_its_tangent(self) -> None:
        self.ok("draw_parametric_function", name="p1", x_expression="t", y_expression="t^2")
        self.ok("draw_tangent_line", curve_name="p1", parameter=1, name="PQ")
        self.assertIn("p1 was deleted", self.ok("delete_object", name="p1", object_type="parametric_function"))
        self.assertEqual(self.follower.records, [])
