"""Constructed points, segments and circles follow the points they were constructed from."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Tuple

from drawables.undefined import is_undefined
from expressions import compiled_expression
from managers.construction_follower import describe_construction

from .test_tool_batch_results import _ToolBatchTestCase

_SET = {"value": None, "min": None, "max": None, "step": None}


class _FollowingCase(_ToolBatchTestCase):
    """The triangle A(0, 0), B(6, 0), C(2, 4) and the tools as the model calls them."""

    def setUp(self) -> None:
        super().setUp()
        self.managers = self.canvas.drawable_manager
        self.follower = self.managers.construction_follower
        self._previous_owner = self.managers.parameter_manager.claim_namespace()
        vertices = [{"x": 0, "y": 0}, {"x": 6, "y": 0}, {"x": 2, "y": 4}]
        self.run_single("create_polygon", vertices=vertices, polygon_type="triangle", name="ABC")

    def tearDown(self) -> None:
        self.managers.parameter_manager.release_namespace(self._previous_owner)

    def ok(self, tool: str, **args: Any) -> str:
        result = self.run_single(tool, **args)
        self.assertFalse(str(result).startswith("Error"), result)
        return str(result)

    def refused(self, tool: str, **args: Any) -> str:
        result = str(self.run_single(tool, **args))
        self.assertTrue(result.startswith("Error"), result)
        return result

    def set(self, name: str, value: float) -> Any:
        return self.run_single("set_parameter", **{**_SET, "name": name, "value": value})

    def move(self, name: str, dx: float, dy: float) -> str:
        return self.ok("translate_object", name=name, x_offset=dx, y_offset=dy)

    def point(self, name: str) -> Any:
        found = self.canvas.get_point_by_name(name)
        self.assertIsNotNone(found, name)
        return found

    def circle(self, name: str) -> Any:
        found = self.managers.circle_manager.get_circle_by_name(name)
        self.assertIsNotNone(found, name)
        return found

    def assert_at(self, name: str, x: float, y: float) -> None:
        found = self.point(name)
        self.assertAlmostEqual(found.x, x, places=9)
        self.assertAlmostEqual(found.y, y, places=9)

    def state(self) -> Dict[str, Any]:
        saved: Dict[str, Any] = json.loads(json.dumps(self.workspace_manager.snapshot_canvas_state()))
        return saved

    def reload(self) -> None:
        self.assertEqual(self.workspace_manager.restore_canvas_state(self.state()), [])


class TestConstructionsFollow(_FollowingCase):
    def test_a_midpoint_follows_and_the_result_says_so(self) -> None:
        self.ok("construct_midpoint", segment_name="AB", name="M")
        result = self.move("A", 2, 2)
        self.assert_at("M", 4, 1)
        self.assertIn("Moved along: M (4, 1).", result)

    def test_every_construction_follows(self) -> None:
        self.ok("construct_perpendicular_bisector", segment_name="AB", name="PQ")
        self.ok("construct_perpendicular_from_point", point_name="C", segment_name="AB", name="CH")
        self.ok("construct_parallel_line", segment_name="AB", point_name="C", name="KL")
        self.ok("construct_angle_bisector", vertex_name="A", p1_name="B", p2_name="C", length=2, name="AT")
        self.ok("construct_circumcircle", triangle_name="ABC", name="c1")
        self.ok("construct_incircle", triangle_name="ABC", name="c2")
        self.move("B", 0, 6)  # AB now runs along y = x
        half = 3 / math.sqrt(2)
        self.assert_at("P", 3 + half, 3 - half)
        self.assert_at("Q", 3 - half, 3 + half)
        self.assert_at("H", 3, 3)
        self.assert_at("K", 2 - half, 4 - half)
        self.assert_at("L", 2 + half, 4 + half)
        direction = math.radians(45) / 2 + math.atan2(4, 2) / 2
        self.assert_at("T", 2 * math.cos(direction), 2 * math.sin(direction))
        around = self.circle("c1")
        for corner in "ABC":
            found = self.point(corner)
            distance = math.hypot(found.x - around.center.x, found.y - around.center.y)
            self.assertAlmostEqual(distance, around.radius, places=9)
        inside = self.circle("c2")
        self.assertAlmostEqual(abs(inside.center.x - inside.center.y) / math.sqrt(2), inside.radius, places=9)

    def test_a_chain_follows(self) -> None:
        self.ok("construct_midpoint", segment_name="AB", name="M")
        self.ok("construct_midpoint", p1_name="M", p2_name="C", name="N")
        self.ok("construct_circumcircle", p1_name="M", p2_name="N", p3_name="B", name="c1")
        self.move("A", 4, 0)
        self.assert_at("M", 5, 0)
        self.assert_at("N", 3.5, 2)
        self.assertAlmostEqual(self.circle("c1").center.x, 5.5)

    def test_what_is_built_on_a_constructed_point_follows(self) -> None:
        self.ok("construct_midpoint", segment_name="AB", name="M")
        median = self.canvas.create_segment(2, 4, 3, 0, name="CM", extra_graphics=False)
        circle = self.canvas.create_circle(3, 0, 1, name="M", extra_graphics=False)
        self.move("B", 2, 0)
        self.assertEqual((median.point2.x, circle.center.x), (4, 4))
        self.assertEqual(median.line_formula, median._calculate_line_algebraic_formula())

    def test_constructions_follow_a_slider(self) -> None:
        self.set("a", 0)
        self.ok("update_point", point_name="A", new_x="a", new_y="2*a")
        self.ok("construct_midpoint", segment_name="AB", name="M")
        report = self.set("a", 2)
        self.assert_at("M", 4, 2)
        self.assertEqual(report["constructions"], ["Moved along: M (4, 2)."])
        self.managers.parameter_manager.apply_live_value("a", 1)
        self.assert_at("M", 3.5, 1)
        self.assertEqual(self.follower.take_notes(), [])

    def test_undo_and_redo(self) -> None:
        self.ok("construct_midpoint", segment_name="AB", name="M")
        self.move("A", 2, 2)
        self.canvas.undo()
        self.assert_at("M", 3, 0)
        self.canvas.redo()
        self.assert_at("M", 4, 1)
        self.move("A", 2, 0)
        self.assert_at("M", 5, 1)
        for _ in range(3):
            self.canvas.undo()
        self.assertIsNone(self.canvas.get_point_by_name("M"))
        self.assertEqual(self.follower.records, [])

    def test_a_saved_drawing_goes_on_following(self) -> None:
        self.ok("construct_midpoint", segment_name="AB", name="M")
        self.ok("construct_circumcircle", triangle_name="ABC", name="c1")
        self.ok("construct_angle_bisector", vertex_name="A", p1_name="B", p2_name="C", length=2, name="AT")
        before = self.state()
        self.reload()
        self.assertEqual(self.state()["Constructions"], before["Constructions"])
        self.move("B", 2, 0)
        self.assert_at("M", 4, 0)
        self.assertAlmostEqual(self.circle("c1").center.x, 4)

    def test_a_record_that_cannot_come_back_is_reported(self) -> None:
        self.ok("construct_midpoint", segment_name="AB", name="M")
        state = self.state()
        state["Constructions"][0]["args"]["inputs"][0] = ["Point", "Z"]
        state["Constructions"].append({"name": "later", "args": {"op": "nine_point_circle"}})
        problems = self.workspace_manager.restore_canvas_state(state)
        self.assertEqual(len(problems), 2)
        self.assertIn("'Z' is missing", problems[0])
        self.assertIn("nine_point_circle", problems[1])
        self.move("B", 2, 0)
        self.assert_at("M", 3, 0)


class TestConstructingAgain(_FollowingCase):
    def test_the_same_construction_gives_the_same_objects(self) -> None:
        calls: List[Any] = [
            ("construct_midpoint", {"segment_name": "AB"}, {"p1_name": "B", "p2_name": "A"}),
            ("construct_perpendicular_bisector", {"segment_name": "AB"}, {"segment_name": "AB", "length": 6}),
            ("construct_parallel_line", {"segment_name": "AB", "point_name": "C"}, None),
            ("construct_angle_bisector", {"vertex_name": "A", "p1_name": "B", "p2_name": "C"}, None),
            ("construct_circumcircle", {"triangle_name": "ABC"}, {"p1_name": "C", "p2_name": "A", "p3_name": "B"}),
            ("construct_incircle", {"triangle_name": "ABC"}, None),
        ]
        for tool, args, again in calls:
            with self.subTest(tool=tool):
                self.ok(tool, **args)
                depth, count = self.undo_depth(), len(self.managers.get_drawables())
                self.assertIn("Used the existing", self.ok(tool, **(again or args)))
                self.assertEqual((self.undo_depth(), len(self.managers.get_drawables())), (depth, count))

    def test_another_length_or_side_is_another_construction(self) -> None:
        self.ok("construct_perpendicular_bisector", segment_name="AB")
        self.ok("construct_perpendicular_bisector", segment_name="AB", length=2)
        self.assertEqual(len(self.follower.records), 2)

    def test_a_deleted_segment_is_drawn_again_between_the_same_points(self) -> None:
        self.ok("construct_perpendicular_bisector", segment_name="AB", name="PQ")
        self.managers.segment_manager.delete_segment_by_name("PQ")
        self.ok("construct_perpendicular_bisector", segment_name="AB")
        self.assertIsNotNone(self.canvas.get_segment_by_name("PQ"))
        self.assertEqual(len(self.follower.records), 1)

    def test_a_point_on_another_one_is_a_point_of_its_own(self) -> None:
        self.move("C", 1, 0)  # isosceles: the foot of the height is the midpoint
        self.ok("construct_midpoint", segment_name="AB", name="M")
        result = self.ok("construct_perpendicular_from_point", point_name="C", segment_name="AB", name="CH")
        self.assertIn("H is a point of its own, at the same place as M now.", result)
        self.move("C", 1, 0)
        self.assert_at("M", 3, 0)
        self.assert_at("H", 4, 0)
        ends = [(s.point1.name, s.point2.name) for s in self.managers.drawables.Segments]
        self.assertIn(("C", "H"), ends)

    def test_a_constructed_circle_is_never_called_after_its_radius(self) -> None:
        self.assertIn(
            "'circumcircle_ABC' centred on 'O'", self.ok("construct_circumcircle", triangle_name="ABC", name="O")
        )
        self.assertIn("'incircle_ABC' centred on", self.ok("construct_incircle", triangle_name="ABC"))
        self.assertIn(
            "Circle 'k1'", self.ok("construct_circumcircle", p1_name="A", p2_name="B", p3_name="O", name="k1")
        )
        self.move("A", 1, 0)
        self.reload()
        self.assertEqual([c.name for c in self.managers.drawables.Circles], ["circumcircle_ABC", "incircle_ABC", "k1"])

    def test_one_undo_step_each(self) -> None:
        for tool, args in (
            ("construct_midpoint", {"segment_name": "AB"}),
            ("construct_perpendicular_from_point", {"point_name": "C", "segment_name": "AB"}),
            ("construct_circumcircle", {"triangle_name": "ABC"}),
        ):
            before = self.state()
            self.ok(tool, **args)
            self.canvas.undo()
            self.assertEqual(self.state(), before)

    def test_a_deleted_circle_is_drawn_again_on_its_centre(self) -> None:
        self.ok("construct_circumcircle", triangle_name="ABC", name="O")
        self.ok("delete_object", name="circumcircle_ABC", object_type="circle")
        self.assertIn("centre of the circumcircle", describe_construction(self.follower.records[0]))
        self.ok("construct_circumcircle", triangle_name="ABC", name="O")
        self.assertIs(self.circle("circumcircle_ABC").center, self.point("O"))
        self.assertEqual(len(self.follower.records), 1)
        self.move("C", 1, 0)
        self.assert_at("O", 3, 7 / 8)
        self.assertAlmostEqual(self.circle("circumcircle_ABC").radius, 25 / 8)


class TestMovedConstructedObjects(_FollowingCase):
    def test_moved_by_itself_it_is_free(self) -> None:
        self.ok("construct_midpoint", segment_name="AB", name="M")
        result = self.move("M", 0, 1)
        self.assertIn("M no longer follows as the midpoint of A and B", result)
        self.move("A", 2, 0)
        self.assert_at("M", 3, 1)

    def test_numbers_free_it_even_when_it_is_used(self) -> None:
        self.ok("construct_midpoint", segment_name="AB", name="M")
        self.canvas.create_segment(2, 4, 3, 0, name="CM", extra_graphics=False)
        result = self.ok("update_point", point_name="M", new_x=3, new_y=1)
        self.assertIn("no longer follows", result)
        self.move("A", 2, 0)
        self.assert_at("M", 3, 1)

    def test_given_the_place_it_has_anyway_it_goes_on_following(self) -> None:
        self.ok("construct_circumcircle", triangle_name="ABC", name="O")
        self.move("C", 1, 0)
        center = self.point("O")
        self.assertAlmostEqual(center.y, 7 / 8)
        self.assertIn("O goes on following", self.ok("update_point", point_name="O", new_x=3, new_y=0.88))
        self.assert_at("O", 3, 7 / 8)
        self.move("C", -1, 0)
        self.assert_at("O", 3, 1)

    def test_it_may_not_move_onto_a_point_that_stays(self) -> None:
        self.ok("construct_midpoint", segment_name="AB", name="M")
        self.assertIn("already exists", self.refused("update_point", point_name="M", new_x=2, new_y=4))
        self.move("A", 2, 0)
        self.assert_at("M", 4, 0)

    def test_a_name_or_a_color_does_not_free_it(self) -> None:
        self.ok("construct_midpoint", segment_name="AB", name="M")
        self.ok("update_point", point_name="M", new_name="N", new_color="red")
        self.move("A", 2, 0)
        self.assert_at("N", 4, 0)

    def test_a_definition_by_parameters_frees_it(self) -> None:
        self.set("a", 3)
        self.ok("construct_midpoint", segment_name="AB", name="M")
        self.assertIn("defined by parameters now", self.ok("update_point", point_name="M", new_x="a", new_y=0))
        self.move("A", 2, 0)
        self.assert_at("M", 3, 0)

    def test_the_whole_figure_moved_together_goes_on_following(self) -> None:
        self.ok("construct_midpoint", segment_name="AB", name="M")
        self.ok("construct_midpoint", segment_name="BC", name="N")
        self.ok("construct_midpoint", segment_name="CA", name="K")
        # AMNK holds the corner A and all three midpoints; moving it leaves B and C behind
        m, n, k = self.point("M"), self.point("N"), self.point("K")
        figure = [self.point("A"), self.point("B"), self.point("C"), m, n, k]
        for move in (
            lambda p: p.translate(3, -2),
            lambda p: p.rotate_around(30, 1, 1),
            lambda p: p.reflect("line", 1, 2, -3),
            lambda p: p.scale(2, 2, 0, 1),
        ):
            for point in figure:
                move(point)
            self.canvas.create_point(50, 50, name="Z", extra_graphics=False)  # any change settles
        self.assertEqual(len(self.follower.records), 3)

    def test_a_reflected_bisector_and_a_longer_one_go_on_following(self) -> None:
        self.ok("construct_perpendicular_bisector", segment_name="AB", name="PQ")
        for name in ("A", "B", "P", "Q"):
            self.point(name).reflect("y_axis")
        self.assertEqual(self.ok("create_label", x=9, y=9, text="t"), "Created Label 'label_A'.")
        self.assert_at("P", -3, -3)
        self.ok("scale_object", name="PQ", sx=2, sy=2, cx=-3, cy=0)
        self.move("A", 2, 0)
        self.assert_at("P", -2, -6)
        self.assert_at("Q", -2, 6)
        self.reload()
        self.move("A", 2, 0)
        self.assert_at("Q", -1, 6)

    def test_shifted_bisector_is_free(self) -> None:
        self.ok("construct_perpendicular_bisector", segment_name="AB", name="PQ")
        self.assertIn("P and Q no longer follow as the perpendicular bisector of A and B", self.move("PQ", 0, 1))

    def test_records_cannot_be_transformed(self) -> None:
        self.ok("construct_midpoint", segment_name="AB", name="M")
        self.refused("translate_object", name="construction1", x_offset=1, y_offset=0)
        self.refused("rotate_object", name="construction1", angle=30, center_x=None, center_y=None)


class TestRunsOfMoves(_FollowingCase):
    """The model moves a whole drawing with one call per object, constructed ones included."""

    def setUp(self) -> None:
        super().setUp()
        self.ok("construct_midpoint", segment_name="AB", name="M")
        self.ok("construct_circumcircle", triangle_name="ABC", name="c1")
        self.ok("construct_perpendicular_bisector", segment_name="AB", name="PQ")

    def run_all(self, tool: str, names: List[str], **args: Any) -> List[str]:
        return self.results_of(*((tool, {"name": name, **args}) for name in names))

    def results_of(self, *calls: Tuple[str, Dict[str, Any]]) -> List[str]:
        return [str(call["result"]) for call in self.run_batch(*calls)[1]]

    def assert_nothing_moved_twice(self, place: Any) -> None:
        for name, x, y in (("A", 0, 0), ("B", 6, 0), ("C", 2, 4), ("M", 3, 0), ("P", 3, -3), ("Q", 3, 3)):
            self.assert_at(name, *place(x, y))
        circle = self.circle("c1")
        self.assertAlmostEqual(circle.center.x, place(3, 1)[0])
        self.assertAlmostEqual(circle.center.y, place(3, 1)[1])
        self.assertEqual(len(self.follower.records), 3)

    def test_translated_in_any_order(self) -> None:
        for names in (["ABC", "c1", "PQ", "M"], ["M", "PQ", "c1", "ABC"], ["A", "M", "B", "c1", "C", "P", "Q"]):
            with self.subTest(names=names):
                results = self.run_all("translate_object", names, x_offset=2, y_offset=1)
                self.assertNotIn("no longer", " ".join(results))
                self.assert_nothing_moved_twice(lambda x, y: (x + 2, y + 1))
                self.run_single("undo")
                self.assert_nothing_moved_twice(lambda x, y: (x, y))

    def test_rotated_and_reflected(self) -> None:
        names = ["ABC", "M", "c1", "PQ"]
        self.run_all("rotate_object", names, angle=90, center_x=0, center_y=0)
        self.assert_nothing_moved_twice(lambda x, y: (-y, x))
        self.run_all("reflect_object", names, axis="y_axis")
        self.assert_nothing_moved_twice(lambda x, y: (y, x))

    def test_those_left_out_follow_and_the_last_result_says_so(self) -> None:
        results = self.run_all("translate_object", ["A", "B"], x_offset=0, y_offset=2)
        self.assert_at("M", 3, 2)
        self.assertNotIn("Moved along", results[0])
        self.assertIn("M (3, 2)", results[1])

    def test_points_given_new_coordinates_with_the_midpoint_worked_out(self) -> None:
        places = {"A": (0.5, 1), "B": (5.12, 0), "M": (2.81, 0.5)}
        self.ok("delete_object", name="ABC", object_type="polygon")
        self.results_of(
            *(("update_point", {"point_name": name, "new_x": x, "new_y": y}) for name, (x, y) in places.items())
        )
        self.assert_at("M", 2.81, 0.5)
        self.assertIsNotNone(self.follower.record_placing(self.point("M")))

    def test_moved_once_with_other_calls_in_between(self) -> None:
        def moved(name: str) -> Tuple[str, Dict[str, Any]]:
            return "translate_object", {"name": name, "x_offset": 2, "y_offset": 1}

        between: List[Tuple[str, Dict[str, Any]]] = [
            ("create_point", {"x": 9, "y": 9, "name": "Z"}),
            ("update_polygon", {"polygon_name": "ABC", "new_color": "red"}),
            ("zoom", {"center_x": 1, "center_y": 1, "range_val": 12, "range_axis": "x"}),
            ("inspect_relation", {"operation": "collinear", "objects": ["A", "B", "M"], "object_types": None}),
        ]
        for call in between:
            for names in (["ABC", "M", "PQ", "c1"], ["M", "ABC", "c1", "PQ"], ["PQ", "c1", "ABC", "M"]):
                with self.subTest(call=call[0], names=names):
                    calls = [moved(name) for name in names]
                    self.results_of(calls[0], call, *calls[1:3], call, calls[3], call)
                    self.assert_nothing_moved_twice(lambda x, y: (x + 2, y + 1))
                    self.run_single("undo")
                    self.assert_nothing_moved_twice(lambda x, y: (x, y))

    def test_moved_after_a_slider_in_the_same_batch(self) -> None:
        self.set("a", 0)
        self.ok("create_point", x="10 + a", y=0, name="E")
        self.ok("construct_midpoint", p1_name="B", p2_name="E", name="N")
        self.results_of(
            ("set_parameter", {**_SET, "name": "a", "value": 2}),
            ("translate_object", {"name": "N", "x_offset": 1, "y_offset": 0}),
        )
        self.assert_at("N", 9, 0)
        self.assertIsNotNone(self.follower.record_placing(self.point("N")))

    def test_a_circle_given_its_worked_out_centre(self) -> None:
        self.results_of(
            ("translate_object", {"name": "C", "x_offset": 1, "y_offset": 3}),
            ("update_circle", {"name": "c1", "new_center_x": 3, "new_center_y": 2.86}),
        )
        self.assertAlmostEqual(self.circle("c1").center.y, 20 / 7)
        self.assertEqual(len(self.follower.records), 3)

    def test_deleted_by_name_after_it_followed(self) -> None:
        self.results_of(
            ("translate_object", {"name": "A", "x_offset": 2, "y_offset": 2}),
            ("delete_object", {"name": "M", "object_type": "point"}),
        )
        self.assertIsNone(self.canvas.get_point_by_name("M"))

    def test_a_run_ends_before_a_call_that_reads_the_drawing(self) -> None:
        self.results_of(
            ("translate_object", {"name": "A", "x_offset": 2, "y_offset": 0}),
            ("construct_midpoint", {"p1_name": "M", "p2_name": "B", "name": "N"}),
        )
        self.assert_at("N", 5, 0)

    def test_a_new_color_is_no_move(self) -> None:
        results = self.results_of(
            ("translate_object", {"name": "A", "x_offset": 2, "y_offset": 0}),
            ("evaluate_expression", {"expression": "M.x"}),
            ("update_point", {"point_name": "M", "new_color": "red"}),
            ("update_circle", {"name": "c1", "new_color": "red"}),
        )
        self.assertEqual(self.follower.held, False)
        self.assertIn("M (4, 0)", results[0])

    def test_a_run_whose_last_call_fails(self) -> None:
        results = self.run_all("translate_object", ["A", "nothing"], x_offset=2, y_offset=0)
        self.assertTrue(results[1].startswith("Error"), results[1])
        self.assertIn("M (4, 0)", results[1])
        self.assertFalse(self.follower.held)


class TestDeletedPartsOfConstructions(_FollowingCase):
    def test_without_an_input_the_rest_stays(self) -> None:
        self.ok("construct_midpoint", segment_name="AB", name="M")
        result = self.ok("delete_object", name="A", object_type="point")
        self.assertIn("M no longer follows as the midpoint of A and B: A was deleted.", result)
        self.assert_at("M", 3, 0)

    def test_deleting_the_segment_or_triangle_cuts_nothing(self) -> None:
        self.ok("construct_midpoint", segment_name="AB", name="M")
        self.managers.segment_manager.delete_segment_by_name("AB")
        self.move("A", 2, 0)
        self.assert_at("M", 4, 0)

    def test_a_deleted_circle_leaves_its_centre_following(self) -> None:
        self.ok("construct_circumcircle", triangle_name="ABC", name="O")
        self.assertNotIn("follow", self.ok("delete_object", name="circumcircle_ABC", object_type="circle"))
        self.reload()
        self.move("B", 2, 0)
        self.assertAlmostEqual(self.point("O").x, 4)

    def test_deleting_the_constructed_point_drops_the_record(self) -> None:
        self.ok("construct_midpoint", segment_name="AB", name="M")
        self.assertNotIn("follow", self.ok("delete_object", name="M", object_type="point"))
        self.assertEqual(self.follower.records, [])
        self.assertNotIn("Constructions", self.state())


class TestUndefinedConstructions(_FollowingCase):
    def setUp(self) -> None:
        super().setUp()
        self.ok("construct_circumcircle", triangle_name="ABC", name="c1")
        self.center = self.circle("c1").center.name

    def _flatten(self) -> str:
        return self.move("C", 1, -4)

    def test_hidden_on_one_line_and_back(self) -> None:
        arc = self.managers.arc_manager.create_circle_arc(point1_name="A", point2_name="B", circle_name="c1")
        area = self.canvas.create_region_colored_area(circle_name="c1")
        result = self._flatten()
        self.assertIn("are hidden now, because the three points are on one line", result)
        for drawable in (self.circle("c1"), self.point(self.center), arc, area):
            self.assertTrue(is_undefined(drawable), drawable.name)
        self.assertFalse(is_undefined(self.canvas.get_segment_by_name("AB")))
        self.assertIn("are shown again", self.move("C", 0, 3))
        for drawable in (self.circle("c1"), self.point(self.center), arc, area):
            self.assertFalse(is_undefined(drawable), drawable.name)
        self.assertAlmostEqual(self.circle("c1").radius, 3)

    def test_no_tool_answers_for_the_last_place(self) -> None:
        self._flatten()
        for tool, args in (
            ("inspect_relation", {"operation": "auto", "objects": ["c1", "AB"], "object_types": ["circle", "segment"]}),
            ("find_intersections", {"object_names": ["c1", "AB"]}),
            ("construct_midpoint", {"p1_name": "A", "p2_name": self.center}),
            ("draw_tangent_line", {"curve_name": "c1", "parameter": 0}),
            ("evaluate_expression", {"expression": f"{self.center}.x"}),
        ):
            with self.subTest(tool=tool):
                self.assertIn("hidden", self.refused(tool, **args))
        self.assertIn("hidden", str(self.run_single("calculate_area", expression="c1")))

    def test_hidden_after_save_and_load(self) -> None:
        self._flatten()
        state = self.state()
        self.reload()
        self.assertEqual(self.state(), state)
        self.assertTrue(is_undefined(self.circle("c1")))
        self.move("C", 0, 3)
        self.assertAlmostEqual(self.circle("c1").radius, 3)

    def test_a_hidden_point_is_not_meant_by_its_last_place(self) -> None:
        self._flatten()
        center = self.point(self.center)
        x, y = center.x, center.y
        self.assertIn("Created", self.ok("create_point", x=x, y=y, name="N", color=None, extra_graphics=False))
        self.assertFalse(is_undefined(self.point("N")))
        circle = self.canvas.create_circle(x, y, 1)
        self.assertIs(circle.center, self.point("N"))

    def test_freed_while_hidden_the_note_says_it_is_shown(self) -> None:
        self._flatten()
        result = self.ok("delete_object", name="C", object_type="point")
        self.assertIn("C was deleted; shown again at their last places", result)

    def test_moved_while_hidden_it_is_free_and_visible(self) -> None:
        self._flatten()
        self.assertIn("no longer follow", self.move("c1", 1, 0))
        self.assertFalse(is_undefined(self.circle("c1")))

    def test_what_is_constructed_from_hidden_points_is_hidden(self) -> None:
        self.ok("construct_midpoint", p1_name="A", p2_name=self.center, name="N")
        self._flatten()
        self.assertTrue(is_undefined(self.point("N")))
        self.move("C", 0, 4)
        self.assertFalse(is_undefined(self.point("N")))

    def test_an_input_hidden_by_a_slider(self) -> None:
        self.set("b", 1)
        self.ok("update_point", point_name="A", new_x="sqrt(b) - 1", new_y=0)
        self.ok("construct_midpoint", segment_name="AB", name="M")
        report = self.set("b", -1)
        self.assertIn("A is not defined", str(report["constructions"]))
        self.assertTrue(is_undefined(self.point("M")))
        self.set("b", 9)
        self.assertFalse(is_undefined(self.point("M")))
        self.assert_at("M", 4, 0)

    def test_a_foot_on_the_point_itself_is_not_an_error(self) -> None:
        self.ok("construct_perpendicular_from_point", point_name="C", segment_name="AB", name="CH")
        self._flatten()
        self.assert_at("H", 3, 0)
        self.reload()
        self.move("C", 0, 2)
        self.assert_at("H", 3, 0)
        self.assertIsNotNone(self.canvas.get_segment_by_name("CH"))


class TestArcsOnFollowingCircles(_FollowingCase):
    def assert_on(self, circle: Any, point: Any) -> None:
        distance = math.hypot(point.x - circle.center.x, point.y - circle.center.y)
        self.assertAlmostEqual(distance, circle.radius, places=9)

    def test_ends_keep_their_direction_on_a_following_circle(self) -> None:
        self.ok("construct_circumcircle", triangle_name="ABC", name="c1")
        circle = self.circle("c1")
        x, y, r = circle.center.x, circle.center.y, circle.radius
        arc = self.managers.arc_manager.create_circle_arc(x + r, y, x, y + r, circle_name="c1")
        self.move("A", -2, -1)
        self.assertNotAlmostEqual(circle.radius, r)
        for point, angle in ((arc.point1, 0), (arc.point2, math.pi / 2)):
            self.assert_on(circle, point)
            self.assertAlmostEqual(math.atan2(point.y - circle.center.y, point.x - circle.center.x), angle)
        self.assertEqual((arc.center_x, arc.radius), (circle.center.x, circle.radius))

    def test_corners_of_the_triangle_stay_corners(self) -> None:
        self.ok("construct_circumcircle", triangle_name="ABC", name="c1")
        self.managers.arc_manager.create_circle_arc(point1_name="A", point2_name="B", circle_name="c1")
        self.move("C", 1, 1)
        self.assert_at("A", 0, 0)
        self.assert_at("B", 6, 0)

    def test_ends_the_circle_depends_on_through_a_midpoint_stay(self) -> None:
        self.ok("construct_midpoint", segment_name="AB", name="M")
        self.canvas.create_circle(3, 0, 3, name="M", extra_graphics=False)
        self.managers.arc_manager.create_circle_arc(point1_name="A", point2_name="B", circle_name="M(3)")
        self.move("B", 2, 0)
        self.assert_at("A", 0, 0)
        self.assert_at("B", 8, 0)
        self.assert_at("M", 4, 0)

    def test_ends_on_a_circle_with_a_slider_radius(self) -> None:
        self.set("r", 2)
        self.ok("create_circle", center_x=10, center_y=0, radius="r", name="k1", color=None)
        arc = self.managers.arc_manager.create_circle_arc(12, 0, 10, 2, circle_name="k1")
        self.set("r", 5)
        self.assertEqual((arc.point1.x, arc.point1.y), (15, 0))
        self.assert_on(self.circle("k1"), arc.point2)

    def _square_with_an_arc_to_its_fourth_corner(self) -> None:
        self.canvas.clear()
        vertices = [{"x": 0, "y": 0}, {"x": 4, "y": 0}, {"x": 4, "y": 4}, {"x": 0, "y": 4}]
        self.ok("create_polygon", vertices=vertices, polygon_type="square", name="ABCD")
        self.ok("construct_circumcircle", p1_name="A", p2_name="B", p3_name="C", name="c1")
        self.managers.arc_manager.create_circle_arc(point1_name="C", point2_name="D", circle_name="c1")

    def test_a_corner_that_moved_with_its_figure_is_not_carried_as_well(self) -> None:
        for dx, dy in ((4, 0), (-4, 0), (0, -4), (4, 4), (1, 2)):
            with self.subTest(offset=(dx, dy)):
                self._square_with_an_arc_to_its_fourth_corner()
                self.move("ABCD", dx, dy)
                self.assert_at("D", dx, 4 + dy)
        self._square_with_an_arc_to_its_fourth_corner()
        self.ok("reflect_object", name="ABCD", axis="y_axis")
        self.assert_at("D", 0, 4)

    def test_an_end_moved_in_the_same_batch(self) -> None:
        for names in (("A", "B", "C", "D"), ("D", "C", "B", "A")):
            self._square_with_an_arc_to_its_fourth_corner()
            self.ok("delete_object", name="ABCD", object_type="polygon")
            self.run_batch(*(("translate_object", {"name": name, "x_offset": 4, "y_offset": 0}) for name in names))
            self.assert_at("D", 4, 4)

    def test_an_end_that_two_arcs_share_is_carried_once(self) -> None:
        self._square_with_an_arc_to_its_fourth_corner()
        self.ok("delete_object", name="ABCD", object_type="polygon")
        self.managers.arc_manager.create_circle_arc(point1_name="D", point2_name="A", circle_name="c1")
        self.run_batch(*(("translate_object", {"name": name, "x_offset": 4, "y_offset": 0}) for name in "ABC"))
        self.assert_at("D", 4, 4)


class TestCanvasTextOfConstructions(_FollowingCase):
    def test_the_filtered_state_says_how_a_named_point_was_constructed(self) -> None:
        self.ok("construct_midpoint", segment_name="AB", name="M")
        self.ok("construct_midpoint", segment_name="BC", name="N")
        state = self.canvas.get_canvas_state_filtered(object_names=["M"])
        self.assertEqual([record["args"]["outputs"] for record in state["Constructions"]], [[["Point", "M"]]])

    def test_records_do_not_count_as_dependants(self) -> None:
        self.canvas.clear()
        for name, x in (("A", 0), ("B", 4)):
            self.canvas.create_point(x, 0, name=name, extra_graphics=False)
        self.ok("construct_midpoint", p1_name="A", p2_name="B", name="M")
        self.ok("update_point", point_name="A", new_x=2, new_y=0)
        self.assert_at("M", 3, 0)

    def test_a_point_may_not_move_onto_a_construction_that_stays(self) -> None:
        self.canvas.clear()
        for name, x in (("A", 0), ("B", 4), ("P", 7)):
            self.canvas.create_point(x, 0, name=name, extra_graphics=False)
        self.ok("construct_midpoint", p1_name="A", p2_name="B", name="M")
        self.assertIn("already exists", self.refused("update_point", point_name="P", new_x=2, new_y=0))
        self.assert_at("P", 7, 0)

    def test_parameters_are_left_as_they_were(self) -> None:
        self.assertEqual(dict(compiled_expression.parameter_values()), {})
