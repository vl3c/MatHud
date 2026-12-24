"""Points that lie on the same spot stay different points for every tool, for undo and for save and load."""

from __future__ import annotations

import json
import math
import unittest
from typing import Any, List

from managers.point_lookup import find_points, names_spelled_in
from view.canvas import Canvas
from workspace.workspace_manager import WorkspaceManager


class CoincidentPointsCase(unittest.TestCase):
    """An isosceles triangle's base AB with its midpoint M and the foot H of its height on one spot."""

    def setUp(self) -> None:
        self.canvas = Canvas(500, 500, draw_enabled=False)
        self.managers = self.canvas.drawable_manager
        self.a = self._point("A", 0, 0)
        self.b = self._point("B", 4, 0)
        self.c = self._point("C", 2, 3)
        self.m = self._point("M", 2, 0)
        self.h = self._point("H", 2, 0)

    def _point(self, name: str, x: float, y: float) -> Any:
        return self.managers.point_manager.create_point(x, y, name, extra_graphics=False, distinct=True)

    def _names(self, class_name: str) -> List[str]:
        return [drawable.name for drawable in self.canvas.get_drawables_by_class_name(class_name)]

    def _reload(self) -> List[str]:
        manager = WorkspaceManager(self.canvas)
        problems: List[str] = manager.restore_canvas_state(json.loads(json.dumps(manager.snapshot_canvas_state())))
        return problems


class TestToolsOnCoincidentPoints(CoincidentPointsCase):
    def test_the_name_says_which_point_a_segment_goes_to(self) -> None:
        median = self.canvas.create_segment(2, 3, 2, 0, name="CM", extra_graphics=False)
        height = self.canvas.create_segment(2, 3, 2, 0, name="CH", extra_graphics=False)
        self.assertIs(median.point2, self.m)
        self.assertIs(height.point2, self.h)
        self.assertEqual(self._names("Segment"), ["CM", "CH"])
        drawn = [
            d.name for d in self.managers.drawables.get_renderables_with_layering() if d.get_class_name() == "Segment"
        ]
        self.assertEqual(drawn, ["CM", "CH"])

    def test_without_a_name_the_segment_that_is_there_is_used(self) -> None:
        height = self.canvas.create_segment(2, 3, 2, 0, name="CH", extra_graphics=False)
        self.assertIs(self.canvas.create_segment(2, 3, 2, 0, extra_graphics=False), height)

    def test_the_name_says_which_point_other_figures_use(self) -> None:
        self.assertIs(self.canvas.create_vector(2, 3, 2, 0, name="CH", extra_graphics=False).tip, self.h)
        self.assertIs(self.canvas.create_circle(2, 0, 1, name="H", extra_graphics=False).center, self.h)
        self.assertIs(self.canvas.create_ellipse(2, 0, 2, 1, name="H", extra_graphics=False).center, self.h)
        triangle = self.canvas.create_polygon([(0, 0), (2, 0), (2, 3)], name="AHC", extra_graphics=False)
        self.assertTrue(any(corner is self.h for corner in triangle.get_vertices()))
        angle = self.managers.angle_manager.create_angle(2, 0, 4, 0, 2, 3, angle_name="angle_BHC", extra_graphics=False)
        self.assertIs(angle.vertex_point, self.h)

    def test_a_second_circle_on_the_other_point_is_a_new_circle(self) -> None:
        first = self.canvas.create_circle(2, 0, 1, name="M", extra_graphics=False)
        second = self.canvas.create_circle(2, 0, 1, name="H", extra_graphics=False)
        self.assertIsNot(first, second)
        self.assertIs(self.canvas.create_circle(2, 0, 1, extra_graphics=False), first)

    def test_deleting_one_point_leaves_the_other(self) -> None:
        self.canvas.create_segment(2, 3, 2, 0, name="CM", extra_graphics=False)
        self.canvas.create_segment(2, 3, 2, 0, name="CH", extra_graphics=False)
        self.canvas.create_circle(2, 0, 1, name="M", extra_graphics=False)
        self.assertTrue(self.managers.point_manager.delete_point_by_name("H"))
        self.assertEqual(self._names("Point"), ["A", "B", "C", "M"])
        self.assertEqual(self._names("Segment"), ["CM"])
        self.assertEqual(self._names("Circle"), ["M(1)"])

    def test_delete_point_asks_for_the_name(self) -> None:
        with self.assertRaises(ValueError) as refused:
            self.managers.point_manager.delete_point(2, 0)
        self.assertIn("M, H", str(refused.exception))
        self.assertEqual(len(self._names("Point")), 5)
        with self.assertRaises(ValueError):
            self.managers.point_manager.delete_point(2, 0, "A")
        self.assertTrue(self.managers.point_manager.delete_point(2, 0, "H"))
        self.assertTrue(self.managers.point_manager.delete_point(2, 0))
        self.assertEqual(self._names("Point"), ["A", "B", "C"])

    def test_delete_segment_asks_for_the_name(self) -> None:
        self.canvas.create_segment(2, 3, 2, 0, name="CM", extra_graphics=False)
        self.canvas.create_segment(2, 3, 2, 0, name="CH", extra_graphics=False)
        delete_segment = self.managers.segment_manager.delete_segment
        with self.assertRaises(ValueError) as refused:
            delete_segment(2, 0, 2, 3)
        self.assertIn("CM, CH", str(refused.exception))
        self.assertTrue(delete_segment(2, 0, 2, 3, "HC"))
        self.assertEqual(self._names("Segment"), ["CM"])

    def test_triangles_are_built_on_the_points_that_close_them(self) -> None:
        for name in ("AH", "HC", "CA"):
            ends = [self.canvas.get_point_by_name(letter) for letter in name]
            self.canvas.create_segment(ends[0].x, ends[0].y, ends[1].x, ends[1].y, name=name)
        self.assertEqual(self._names("Triangle"), ["ACH"])
        triangle = self.canvas.get_drawables_by_class_name("Triangle")[0]
        self.assertTrue(any(corner is self.h for corner in triangle.get_vertices()))
        self.assertEqual(len(self._names("Segment")), 3)


class TestRoundedCoordinates(CoincidentPointsCase):
    """The canvas text shows six significant digits, so the model draws to (0.333333, 0), not to M itself."""

    def setUp(self) -> None:
        super().setUp()
        self.third = self._point("T", 1 / 3, 2 / 3)

    def test_a_segment_to_the_printed_coordinates_attaches_to_the_point(self) -> None:
        self.assertIs(self.canvas.create_segment(2, 3, 0.333333, 0.666667, extra_graphics=False).point2, self.third)
        self.assertEqual(len(self._names("Point")), 6)

    def test_other_figures_attach_too(self) -> None:
        self.assertIs(self.canvas.create_circle(0.333333, 0.666667, 1, extra_graphics=False).center, self.third)
        self.assertIs(self.canvas.create_vector(0.333333, 0.666667, 5, 5, extra_graphics=False).origin, self.third)
        self.canvas.create_polygon([(0.333333, 0.666667), (4, 0), (2, 3)], extra_graphics=False)
        angle = self.managers.angle_manager.create_angle(0.333333, 0.666667, 4, 0, 2, 3, extra_graphics=False)
        self.assertIs(angle.vertex_point, self.third)

    def test_a_named_point_is_found_from_two_decimals(self) -> None:
        self.assertIs(self.canvas.create_segment(2, 3, 0.33, 0.67, name="CT", extra_graphics=False).point2, self.third)

    def test_without_the_name_two_decimals_are_another_place(self) -> None:
        self.assertIsNot(self.canvas.create_segment(2, 3, 0.33, 0.67, extra_graphics=False).point2, self.third)

    def test_a_named_point_is_meant_by_the_whole_number_it_nearly_has(self) -> None:
        """A point placed by its angle: the model works out (2, 3.4641) and names the segment."""
        placed = self._point("P", 1.99999, 3.46411)
        segment = self.canvas.create_segment(2, 3.4641, 4, 0, name="PB", extra_graphics=False)
        self.assertIs(segment.point1, placed)
        near = self._point("N", 5.999, 1)
        self.assertIsNot(self.canvas.create_segment(6, 1, 4, 0, name="NB", extra_graphics=False).point1, near)

    def test_a_named_point_is_meant_by_the_zero_it_nearly_has(self) -> None:
        placed = self._point("P", -4, -2.9e-5)  # at angle 3.1416 of a circle of radius 4
        self.assertIs(self.canvas.create_segment(-4, 0, 4, 0, name="PB", extra_graphics=False).point1, placed)
        near = self._point("N", -6, 0.001)
        self.assertIsNot(self.canvas.create_segment(-6, 0, 4, 0, name="NB", extra_graphics=False).point1, near)

    def test_a_named_point_elsewhere_is_not_used(self) -> None:
        segment = self.canvas.create_segment(2, 3, 5, 5, name="CT", extra_graphics=False)
        self.assertIsNot(segment.point2, self.third)
        self.assertEqual((segment.point2.x, segment.point2.y), (5, 5))

    def test_a_point_at_the_coordinates_wins_over_a_named_one_nearby(self) -> None:
        near = self._point("N", 0.3334, 0.6667)
        found = find_points(self.managers.drawables.Points, [(0.3334, 0.6667)], "T")[0]
        self.assertIs(found.point, near)

    def test_a_named_point_close_by_is_not_what_exact_coordinates_mean(self) -> None:
        """A computed place, such as a centre, is never pulled onto the user's point beside it."""
        self._point("O", 2.5, 1.62)
        self.assertEqual(self.canvas.create_circle(2.5, 1.6238095238, 2, name="O").center.y, 1.6238095238)
        self._point("D", 3.02, 0.5)
        self.assertEqual(self.canvas.create_segment(-3, 0.5, 3, 0.5, name="DE", extra_graphics=False).point2.x, 3)

    def test_a_vertex_given_twice_is_refused(self) -> None:
        points = len(self._names("Point"))
        with self.assertRaises(ValueError):
            self.canvas.create_polygon([(0.333333, 0.666667), (4, 0), (2, 3), (0.333333, 0.666667)])
        with self.assertRaises(ValueError):
            self.managers.angle_manager.create_angle(0.333333, 0.666667, 0.333333, 0.666667, 2, 3)
        self.assertEqual(len(self._names("Point")), points)

    def test_long_whole_numbers_are_printed_in_full(self) -> None:
        self._point("W", 1234567, 0)
        self.assertEqual(self.canvas.create_segment(1234570, 0, 0, 5, extra_graphics=False).point1.x, 1234570)

    def test_a_delete_with_an_unknown_name_says_what_is_there(self) -> None:
        with self.assertRaises(ValueError) as refused:
            self.managers.point_manager.delete_point(4, 0, "point B")
        self.assertIn("there is B", str(refused.exception))

    def test_delete_point_reads_printed_coordinates(self) -> None:
        self.assertTrue(self.managers.point_manager.delete_point(0.333333, 0.666667))
        self.assertIsNone(self.canvas.get_point_by_name("T"))

    def test_names_spelled_in_a_requested_name(self) -> None:
        self.assertEqual(names_spelled_in("CH"), ["C", "H"])
        self.assertEqual(names_spelled_in("A'B''"), ["A'", "B''"])
        self.assertEqual(names_spelled_in("angle_ABC"), ["A", "B", "C"])
        self.assertEqual(names_spelled_in("ab"), ["A", "B"])
        self.assertEqual(names_spelled_in(None), [])


class TestCollapsedFigures(CoincidentPointsCase):
    """A figure whose corners meet for a moment can be copied for undo, moved, saved and loaded."""

    def _collapse(self, polygon: Any, onto: Any, corner: Any) -> None:
        corner.x, corner.y = onto.x, onto.y
        self.assertEqual(len(polygon.get_vertices()), len({id(point) for point in polygon.get_vertices()}))

    def test_undo_and_transforms_of_a_collapsed_triangle(self) -> None:
        triangle = self.canvas.create_polygon([(0, 0), (4, 0), (2, 3)], name="ABC", extra_graphics=False)
        self._collapse(triangle, self.b, self.c)
        self.canvas.undo_redo_manager.archive()
        self.canvas.transformations_manager.translate_object("ABC", 1, 0)
        self.assertEqual([(p.x, p.y) for p in (self.a, self.b, self.c)], [(1, 0), (5, 0), (5, 0)])
        self.canvas.undo_redo_manager.undo()
        restored = self.canvas.get_drawables_by_class_name("Triangle")[0]
        self.assertEqual(sorted((p.x, p.y) for p in restored.get_vertices()), [(0, 0), (4, 0), (4, 0)])

    def test_every_polygon_class_survives_corners_that_meet(self) -> None:
        for sides in range(3, 13):
            canvas = Canvas(500, 500, draw_enabled=False)
            corners = [
                (10 * math.cos(2 * math.pi * k / sides + 0.1), 10 * math.sin(2 * math.pi * k / sides + 0.1))
                for k in range(sides)
            ]
            polygon = canvas.create_polygon(corners, extra_graphics=False)
            first, second = polygon.get_vertices()[:2]
            second.x, second.y = first.x, first.y
            before = [(p.name, p.x, p.y) for p in polygon.get_vertices()]
            canvas.undo_redo_manager.archive()
            copied = canvas.undo_redo_manager.capture_state()
            self.assertIsNotNone(copied)
            manager = WorkspaceManager(canvas)
            problems = manager.restore_canvas_state(json.loads(json.dumps(manager.snapshot_canvas_state())))
            self.assertEqual(problems, [], f"{sides} sides")
            loaded = next(iter(canvas.drawable_manager.drawables.iter_polygons()))
            self.assertEqual(sorted((p.name, p.x, p.y) for p in loaded.get_vertices()), sorted(before))
            self.assertEqual(len(canvas.get_drawables_by_class_name("Segment")), sides)

    def test_a_flattened_quadrilateral_comes_back(self) -> None:
        d = self._point("D", 4, 3)
        self.canvas.create_polygon([(0, 0), (4, 0), (4, 3), (2, 3)], name="ABDC", extra_graphics=False)
        d.y = self.c.y = 0
        self.assertEqual(self._reload(), [])
        self.assertEqual(self._names("Quadrilateral"), ["ABDC"])

    def test_save_and_load_keep_points_and_segments_apart(self) -> None:
        self.canvas.create_segment(2, 3, 2, 0, name="CM", extra_graphics=False)
        self.canvas.create_segment(2, 3, 2, 0, name="CH", color="red", extra_graphics=False)
        self.canvas.create_vector(0, 0, 2, 0, name="AM", extra_graphics=False)
        self.canvas.create_vector(0, 0, 2, 0, name="AH", extra_graphics=False)
        self.canvas.create_circle(2, 0, 1, name="H", extra_graphics=False)
        self.canvas.create_ellipse(2, 0, 2, 1, name="H", extra_graphics=False)
        self.canvas.create_polygon([(0, 0), (2, 0), (2, 3)], name="AHC", extra_graphics=False)
        before = json.dumps(WorkspaceManager(self.canvas).snapshot_canvas_state()["Segments"])
        self.assertEqual(self._reload(), [])
        self.assertEqual(self._names("Point"), ["A", "B", "C", "M", "H"])
        self.assertEqual(self._names("Vector"), ["AM", "AH"])
        self.assertEqual(json.dumps(WorkspaceManager(self.canvas).snapshot_canvas_state()["Segments"]), before)
        foot = self.canvas.get_point_by_name("H")
        for class_name in ("Circle", "Ellipse"):
            self.assertIs(self.canvas.get_drawables_by_class_name(class_name)[0].center, foot)
        self.assertTrue(any(p is foot for p in self.canvas.get_drawables_by_class_name("Triangle")[0].get_vertices()))

    def test_a_segment_without_length_comes_back(self) -> None:
        self.canvas.create_segment(2, 3, 2, 0, name="CH", extra_graphics=False)
        self.c.y = 0
        self.assertEqual(self._reload(), [])
        self.assertEqual(self._names("Segment"), ["CH"])

    def test_an_angle_lives_on_after_its_arms_met(self) -> None:
        angle = self.managers.angle_manager.create_angle(0, 0, 4, 0, 2, 3, extra_graphics=False)
        degrees = angle.angle_degrees
        self.c.x, self.c.y = 4, 0
        angle.update_points_based_on_segments()
        self.c.x, self.c.y = 2, 3
        angle.update_points_based_on_segments()
        self.assertAlmostEqual(angle.angle_degrees, degrees)


class TestToolsStillRefuseFlatInput(CoincidentPointsCase):
    def test_a_side_without_length_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            self.canvas.create_segment(2, 0, 2, 0, name="MH")
        with self.assertRaises(ValueError):
            self.canvas.create_polygon([(0, 0), (2, 0), (2, 0), (2, 3)], name="AMHC")
        with self.assertRaises(ValueError):
            self.canvas.create_polygon([(0, 0), (1, 1), (2, 2), (3, 3)])
        with self.assertRaises(ValueError):
            self.managers.angle_manager.create_angle(2, 0, 2, 0, 2, 3)
        self.assertEqual(len(self._names("Point")), 5)
        self.assertEqual(self._names("Segment"), [])


if __name__ == "__main__":
    unittest.main()
