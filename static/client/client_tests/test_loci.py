"""Paths of points (trace_locus): what they look like, that they follow the figure, and the drawing."""

from __future__ import annotations

import math
from typing import Any, List

from drawables.undefined import is_undefined
from expressions import compiled_expression
from managers import locus_manager
from rendering.helpers.locus_renderer import render_locus_helper
from rendering.signature_state import signature_state

from .test_construction_following import _FollowingCase


class _Primitives:
    def __init__(self) -> None:
        self.lines: List[Any] = []
        self.texts: List[str] = []

    def stroke_polyline(self, points: Any, stroke: Any) -> None:
        self.lines.append(list(points))

    def draw_text(self, text: str, *args: Any, **kwargs: Any) -> None:
        self.texts.append(text)


class TestLoci(_FollowingCase):
    """The triangle ABC has its corners at (0, 0), (6, 0) and (2, 4)."""

    def trace(self, point: str, moving: str, **args: Any) -> Any:
        return self.run_single("trace_locus", point_name=point, moving=moving, **{"name": None, "color": None, **args})

    def locus(self, name: str = "L1") -> Any:
        return self.managers.locus_manager.get_locus(name)

    def add_midpoint_on_circle(self) -> None:
        """M is the middle of B (6, 0) and P, which is on a circle of radius 4 around A."""
        self.ok("create_circle", center_x=0, center_y=0, radius=4, name="c1")
        self.ok("create_point_on_curve", curve_name="c1", parameter=1, name="P")
        self.ok("construct_midpoint", p1_name="P", p2_name="B", name="M")

    def test_a_point_running_round_a_circle(self) -> None:
        self.add_midpoint_on_circle()
        places = [(self.point(name).x, self.point(name).y) for name in "PM"]
        result = self.trace("M", "P")
        self.assertEqual(result["path"]["on"], "the circle with centre (3, 0) and radius 2")
        self.assertEqual((result["path"]["x"], result["path"]["y"]), ([1, 5], [-2, 2]))
        self.assertEqual([(self.point(name).x, self.point(name).y) for name in "PM"], places)

    def test_a_slider_that_places_the_point(self) -> None:
        self.set("a", 1)
        self.ok("create_point", x="a", y="2*a+1", name="P")
        self.assertEqual(self.trace("P", "a")["path"]["on"], "the line y = 2x + 1")
        self.assertEqual(compiled_expression.parameter_value("a"), 1)
        self.set("a", 3)
        self.assert_at("P", 3, 7)

    def test_a_parabola_from_focus_and_directrix(self) -> None:
        """The meeting point of the perpendicular bisector of FP and the perpendicular in P."""
        self.ok("create_segment", x1=-10, y1=-2, x2=10, y2=-2, name="DE")
        self.ok("create_point_on_curve", curve_name="DE", parameter=0.7, name="P")
        self.canvas.create_segment(self.point("P").x, -2, 2, 4, name="PC", extra_graphics=False)
        self.ok("construct_perpendicular_bisector", segment_name="PC", name="GH")
        self.ok("construct_parallel_line", point_name="P", segment_name="AB", name="RS")
        self.ok("construct_perpendicular_bisector", segment_name="RS", name="TU")
        found = self.run_single("find_intersections", object_names=["GH", "TU"], place_points=True, extend_lines=True)
        self.trace(found["point_names"][0], "P")
        for run in self.locus().path.runs:
            for x, y in run:
                self.assertAlmostEqual(math.hypot(x - 2, y - 4), y + 2, 6)

    def test_it_follows_the_figure(self) -> None:
        self.add_midpoint_on_circle()
        self.trace("M", "P")
        number = self.locus().drawn_state()
        self.ok("update_point", point_name="P", new_x=-9, new_y=0)
        self.assertEqual(self.locus().drawn_state(), number, "the same path, only P is elsewhere on it")
        self.move("B", 2, 2)
        self.assertEqual(self.locus().shape, "the circle with centre (4, 1) and radius 2")
        self.canvas.undo()
        self.assertEqual(self.locus().shape, "the circle with centre (3, 0) and radius 2")

    def test_another_slider_changes_it(self) -> None:
        self.set("a", 1)
        self.set("b", 1)
        self.ok("create_point", x="a", y="b", name="P")
        self.trace("P", "a")
        self.managers.parameter_manager.apply_live_value("b", 2)
        self.managers.parameter_manager.settle(["b"])
        self.assertEqual(self.locus().shape, "the line y = 2")

    def test_the_slider_that_places_the_mover_does_not_change_its_path(self) -> None:
        self.set("a", 1)
        self.ok("create_circle", center_x=0, center_y=0, radius=4, name="c1")
        self.ok("create_point_on_curve", curve_name="c1", parameter="a", name="P")
        self.ok("construct_midpoint", p1_name="P", p2_name="B", name="M")
        self.trace("M", "P")
        drawn = self.locus().drawn_state()
        self.set("a", 2)
        self.assertEqual(self.locus().drawn_state(), drawn)
        self.ok("create_point", x="a", y=0, name="Q")
        self.ok("construct_midpoint", p1_name="P", p2_name="Q", name="N")
        self.trace("N", "P")
        self.assertEqual(self.locus("L2").shape, "the circle with centre (1, 0) and radius 2")
        self.set("a", 4)
        self.assertEqual(self.locus("L2").shape, "the circle with centre (2, 0) and radius 2")

    def test_a_path_that_cannot_be_calculated_is_hidden_with_a_note(self) -> None:
        self.add_midpoint_on_circle()
        self.trace("M", "P")

        def fail(*args: Any) -> None:
            raise ZeroDivisionError("no way")

        works = locus_manager.sample_path
        locus_manager.sample_path = fail
        try:
            result = str(self.ok("translate_object", name="B", x_offset=2, y_offset=0))
        finally:
            locus_manager.sample_path = works
        self.assertIn("The path L1 of M is hidden now, because it could not be calculated (no way)", result)
        self.assertTrue(is_undefined(self.locus()))
        self.ok("translate_object", name="B", x_offset=-2, y_offset=0)
        self.assertEqual(self.locus().shape, "the circle with centre (3, 0) and radius 2")

    def test_hidden_without_a_path_and_shown_again(self) -> None:
        self.add_midpoint_on_circle()
        self.trace("M", "P")
        self.assertIn(
            "The path L1 of M is hidden now, because P is not on a curve",
            self.ok("delete_object", name="c1", object_type="circle"),
        )
        self.assertTrue(is_undefined(self.locus()))
        self.canvas.undo()
        self.assertFalse(is_undefined(self.locus()))

    def test_deleted_with_its_point(self) -> None:
        self.add_midpoint_on_circle()
        self.trace("M", "P")
        result = self.ok("delete_object", name="M", object_type="point")
        self.assertIn("The path L1 of M was deleted with M.", result)
        self.assertIsNone(self.locus())
        self.canvas.undo()
        self.assertIs(self.locus().point, self.point("M"))

    def test_deleted_by_itself(self) -> None:
        self.add_midpoint_on_circle()
        self.trace("M", "P")
        self.assertIn("Deleted the path L1.", self.ok("delete_object", name="L1", object_type="function"))
        self.assertIsNone(self.locus())

    def test_a_slider_that_a_path_needs_is_kept(self) -> None:
        self.set("a", 1)
        self.ok("create_point", x="a", y="a", name="P")
        self.trace("P", "a")
        self.ok("update_point", point_name="P", new_x=1, new_y=1)
        self.assertIn("is used by L1", self.refused("delete_object", name="a", object_type="parameter"))

    def test_refusals_say_what_to_do(self) -> None:
        self.add_midpoint_on_circle()
        for point, moving, reason in (
            ("Z", "P", "Point 'Z' not found"),
            ("M", "z", "neither a slider nor a point"),
            ("M", "B", "put it on one first"),
            ("P", "P", "runs along its own curve"),
            ("C", "P", "it does not move"),
        ):
            self.assertIn(reason, str(self.trace(point, moving)))
        self.assertIsNone(self.locus())

    def test_traced_twice_it_is_the_same_path(self) -> None:
        self.add_midpoint_on_circle()
        self.trace("M", "P")
        self.assertIn("was there already", self.trace("M", "P", color="red")["note"])
        self.assertEqual(self.locus().color, "red")
        self.assertIsNone(self.locus("L2"))

    def test_saved_and_restored(self) -> None:
        self.add_midpoint_on_circle()
        self.trace("M", "P", name="ring", color="green")
        before = self.state()
        self.reload()
        self.assertEqual(self.state(), before)
        self.assertIs(self.locus("ring").point, self.point("M"))

    def test_a_function_without_bounds_uses_the_visible_range(self) -> None:
        self.ok("draw_function", name="f", function_string="1/x")
        self.ok("create_point_on_curve", curve_name="f", parameter=1, name="P")
        self.ok("construct_midpoint", p1_name="P", p2_name="A", name="M")
        path = self.trace("M", "P")["path"]
        self.assertEqual((path["goes_to_infinity"], path["pieces"]), (True, 2))
        self.assertIsNotNone(self.locus().x_range)

    def test_live_changes_look_only_now_and_then(self) -> None:
        self.set("a", 1)
        self.set("b", 1)
        self.ok("create_point", x="a", y="b", name="P")
        self.trace("P", "a")
        clock = [0.0]
        self.managers.locus_manager._now = lambda: clock[0]
        self.managers.locus_manager._next_live_look = 0.0
        shapes = []
        for seconds, value in ((0.0, 2), (0.05, 3), (0.2, 4)):
            clock[0] = seconds
            self.managers.parameter_manager.apply_live_value("b", value)
            shapes.append(self.locus().shape)
        self.assertEqual(shapes, ["the line y = 2", "the line y = 2", "the line y = 4"])

    def test_a_live_path_is_rough_until_the_drag_ends(self) -> None:
        self.set("a", 1)
        self.set("b", 1)
        self.ok("create_point", x="a", y="sin(a) + b", name="P")
        self.trace("P", "a")
        manager = self.managers.locus_manager
        places = [len(self.locus().path.runs[0])]
        manager._next_live_look = 0.0
        self.managers.parameter_manager.apply_live_value("b", 2)
        places.append(len(self.locus().path.runs[0]))
        self.managers.parameter_manager.settle(["b"])
        places.append(len(self.locus().path.runs[0]))
        self.assertEqual(places[0], places[2])
        self.assertLess(places[1], places[0])

    def test_a_slow_path_waits_for_the_end_of_the_drag(self) -> None:
        self.set("a", 1)
        self.set("b", 1)
        self.ok("create_point", x="a", y="b", name="P")
        self.trace("P", "a")
        clock = [100.0]

        def now() -> float:
            clock[0] += 1.0  # every look takes long
            return clock[0]

        self.managers.locus_manager._now = now
        self.managers.locus_manager._next_live_look = 0.0
        shapes = []
        for value in (2, 3):
            clock[0] += 100.0
            self.managers.parameter_manager.apply_live_value("b", value)
            shapes.append(self.locus().shape)
        self.managers.parameter_manager.settle(["b"])
        shapes.append(self.locus().shape)
        self.assertEqual(shapes, ["the line y = 2", "the line y = 2", "the line y = 3"])

    def test_the_way_back_is_on_the_path_too(self) -> None:
        """An intersection runs on to both sides from where the point is now."""
        self.ok("create_circle", center_x=0, center_y=0, radius=3, name="c9")
        self.ok("create_point_on_curve", curve_name="c9", parameter=1, name="P")
        self.ok("create_point", x=1, y=0, name="K")
        self.canvas.create_segment(self.point("P").x, self.point("P").y, 1, 0, name="PK", extra_graphics=False)
        self.ok("draw_function", name="f", function_string="x^2/4 - 3")
        found = self.run_single("find_intersections", object_names=["PK", "f"], place_points=True, extend_lines=True)
        hit = self.point(found["point_names"][0])
        self.trace(hit.name, "P")
        places = [place for run in self.locus().path.runs for place in run]
        for angle in (0.9, 0.5, 1.2):
            self.ok("update_point", point_name="P", new_x=3 * math.cos(angle), new_y=3 * math.sin(angle))
            away = min(math.hypot(x - hit.x, y - hit.y) for x, y in places)
            self.assertLess(away, 0.6, f"at {angle}")

    def test_a_point_that_stands_still_at_the_origin_has_no_path(self) -> None:
        """The inscribed angle's circle keeps its centre, which only trembles by rounding."""
        self.ok("create_circle", center_x=0, center_y=0, radius=3, name="c9")
        for name, angle in (("U", 0), ("V", math.pi)):
            self.ok("create_point_on_curve", curve_name="c9", parameter=angle, name=name)
        self.ok("create_point_on_curve", curve_name="c9", parameter=1.4, name="P")
        result = self.ok("construct_circumcircle", triangle_name=None, p1_name="U", p2_name="V", p3_name="P")
        self.assertIsNotNone(result)
        centre = self.canvas.get_drawables_by_class_name("Circle")[-1].center.name
        self.assertIn("has no path", str(self.run_single("trace_locus", point_name=centre, moving="P")))

    def test_traced_again_over_the_present_view(self) -> None:
        self.ok("draw_function", name="f", function_string="x^2/4")
        self.ok("create_point_on_curve", curve_name="f", parameter=1, name="P")
        self.ok("construct_midpoint", p1_name="P", p2_name="A", name="M")
        self.trace("M", "P")
        first = self.locus().x_range
        self.canvas.coordinate_mapper.set_visible_bounds(-50, 50, 50, -50)
        self.trace("M", "P")
        second = self.locus().x_range
        self.assertLess(second[0], first[0] - 10)
        self.assertGreater(self.locus().path.x_range[1], 20)

    def test_undo_brings_a_path_back_for_the_slider_as_it_was(self) -> None:
        """What was archived during an animation holds a path that was behind the slider."""
        self.set("a", 1)
        self.set("b", 1)
        self.ok("create_point", x="a", y="b", name="P")
        self.trace("P", "a")
        self.managers.locus_manager._next_live_look = float("inf")
        self.managers.parameter_manager.apply_live_value("b", 2)
        self.ok("create_point", x=5, y=5, name="Z")
        self.ok("undo")
        self.assertEqual((self.locus().shape, self.point("P").y), ("the line y = 2", 2))

    def test_drawn_with_gaps_and_its_name(self) -> None:
        self.ok("draw_function", name="f", function_string="1/x")
        self.ok("create_point_on_curve", curve_name="f", parameter=1, name="P")
        self.ok("construct_midpoint", p1_name="P", p2_name="A", name="M")
        self.trace("M", "P")
        primitives = _Primitives()
        render_locus_helper(primitives, self.locus(), self.canvas.coordinate_mapper, {})
        self.assertEqual((len(primitives.lines), primitives.texts), (2, ["L1"]))
        before = signature_state(self.locus())
        self.move("A", 1, 1)
        self.assertNotEqual(signature_state(self.locus()), before)
