"""inspect_relation with in_general: does a relation hold wherever the points are?"""

from __future__ import annotations

from typing import Any, Dict, List

from .test_construction_following import _FollowingCase


class TestGeneralRelation(_FollowingCase):
    """The triangle ABC has its corners at (0, 0), (6, 0) and (2, 4)."""

    def segment(self, start: str, end: str) -> str:
        first, second = self.point(start), self.point(end)
        self.canvas.create_segment(first.x, first.y, second.x, second.y, extra_graphics=False)
        for segment in self.canvas.get_drawables_by_class_name("Segment"):
            if {segment.point1.name, segment.point2.name} == {start, end}:
                return str(segment.name)
        raise AssertionError(f"no segment {start}{end}")

    def in_general(self, operation: str, kind: str, *names: str) -> Dict[str, Any]:
        found = self.run_single(
            "inspect_relation",
            operation=operation,
            objects=list(names),
            object_types=[kind] * len(names),
            in_general=True,
        )
        self.assertTrue(found["result"], found)
        answer: Dict[str, Any] = found["in_general"]
        return answer

    def add_midpoints(self) -> None:
        for name, ends in (("D", "BC"), ("E", "CA"), ("F", "AB")):
            self.ok("construct_midpoint", p1_name=ends[0], p2_name=ends[1], name=name)

    def intersection(self, *names: str) -> List[str]:
        found = self.run_single("find_intersections", object_names=list(names), place_points=True, extend_lines=True)
        return [str(name) for name in found["point_names"]]

    def test_medians_meet_in_any_triangle(self) -> None:
        self.add_midpoints()
        before = self.canvas.get_canvas_state()
        medians = [self.segment(*ends) for ends in ("AD", "BE", "CF")]
        after_drawing = self.canvas.get_canvas_state()
        answer = self.in_general("concurrent", "segment", *medians)
        self.assertEqual((answer["result"], answer["trials"], answer["moved"]), (True, 12, ["A", "B", "C"]), answer)
        self.assertNotEqual(before, after_drawing)
        self.assertEqual(self.canvas.get_canvas_state(), after_drawing, "only a copy is moved")

    def test_a_midpoint_typed_as_coordinates_is_a_coincidence(self) -> None:
        self.ok("create_point", x=3, y=0, name="M")
        answer = self.in_general("collinear", "point", "A", "M", "B")
        self.assertFalse(answer["result"])
        self.assertIn("for example with A = (", answer["explanation"])

    def test_euler_line(self) -> None:
        self.add_midpoints()
        [centroid] = self.intersection(self.segment("A", "D"), self.segment("B", "E"))
        self.ok("construct_perpendicular_from_point", point_name="A", segment_name="BC", name="H1")
        self.ok("construct_perpendicular_from_point", point_name="B", segment_name="CA", name="H2")
        heights = [segment.name for segment in self.canvas.get_drawables_by_class_name("Segment")][-2:]
        [orthocentre] = self.intersection(*heights)
        self.ok("construct_circumcircle", p1_name="A", p2_name="B", p3_name="C", name="cc")
        center = self.circle("cc").center.name
        self.assertTrue(self.in_general("collinear", "point", centroid, orthocentre, center)["result"])

    def test_equal_circles_with_kept_radii(self) -> None:
        self.ok("create_circle", center_x=0, center_y=0, radius=5, name="c1")
        self.ok("create_circle", center_x=6, center_y=0, radius=5, name="c2")
        chord = self.segment(*self.intersection("c1", "c2"))
        answer = self.in_general("perpendicular", "segment", chord, self.segment("A", "B"))
        self.assertTrue(answer["result"], answer)
        self.assertIn("The size of c1, c2 was kept.", answer["explanation"])

    def test_typed_points_may_stay_while_a_slider_moves(self) -> None:
        self.set("s", 3)
        for name, x, y in (("P", 10, 0), ("Q", "10+s", 0), ("R", "10+s", "s"), ("S", 10, "s")):
            self.ok("create_point", x=x, y=y, name=name)
        answer = self.in_general("perpendicular", "segment", self.segment("P", "R"), self.segment("Q", "S"))
        self.assertEqual(answer["result"], "only while fixed", answer)
        self.assertEqual(answer["fixed"], ["P"])
        self.assertIn("random places of s ", answer["explanation"])
        self.assertIn("as long as P stays fixed", answer["explanation"])

    def test_a_point_on_a_side_does_not_make_a_typed_right_angle_general(self) -> None:
        for name, x, y in (("P", 10, 0), ("Q", 14, 0), ("R", 10, 3)):
            self.ok("create_point", x=x, y=y, name=name)
        self.ok("create_point_on_curve", curve_name=self.segment("Q", "R"), parameter=0.3, name="S")
        answer = self.in_general("perpendicular", "segment", self.segment("P", "Q"), self.segment("P", "R"))
        self.assertIs(answer["result"], False, answer)

    def test_a_tangent_at_a_number_is_named(self) -> None:
        self.ok("create_circle", center_x=10, center_y=0, radius=2, name="c1")
        self.ok("create_point_on_curve", curve_name="c1", parameter=1, name="T")
        self.ok("draw_tangent_line", curve_name="c1", parameter=1)
        tangent = self.canvas.get_drawables_by_class_name("Segment")[-1].name
        radius = self.segment(self.circle("c1").center.name, "T")
        answer = self.in_general("perpendicular", "segment", radius, tangent)
        self.assertFalse(answer["result"], answer)
        self.assertIn("give both the same slider", answer["explanation"])

    def test_an_intersection_that_vanishes_on_the_way(self) -> None:
        """A line through one common point of two circles meets them in D and E; then FDE is similar to FPQ."""
        self.ok("create_circle", center_x=-2, center_y=0, radius=3, name="c1")
        self.ok("create_circle", center_x=4, center_y=0, radius=4, name="c2")
        common, other = self.intersection("c1", "c2")
        self.ok("create_point_on_curve", curve_name="c1", parameter=2, name="K")
        [second] = [name for name in self.intersection(self.segment("K", common), "c2") if name != common]
        centers = [self.circle(name).center.name for name in ("c1", "c2")]
        for corners in ((other, "K", second), (other, *centers)):
            vertices = [{"x": self.point(name).x, "y": self.point(name).y} for name in corners]
            self.ok("create_polygon", vertices=vertices, polygon_type="triangle")
        triangles = [triangle.name for triangle in self.canvas.get_drawables_by_class_name("Triangle")][-2:]
        answer = self.in_general("similar", "triangle", *triangles)
        self.assertTrue(answer["result"], answer)

    def test_butterfly_theorem(self) -> None:
        """Points of the circle that nearly meet would leave the answer to rounding."""
        self.ok("create_circle", center_x=0, center_y=0, radius=5, name="c1")
        for name, angle in (("P", 0), ("Q", 3), ("K", 1), ("L", 2)):
            self.ok("create_point_on_curve", curve_name="c1", parameter=angle, name=name)
        self.ok("construct_midpoint", p1_name="P", p2_name="Q", name="M")
        [across_k] = [name for name in self.intersection(self.segment("K", "M"), "c1") if name != "K"]
        [across_l] = [name for name in self.intersection(self.segment("L", "M"), "c1") if name != "L"]
        chord = self.segment("P", "Q")
        [first] = self.intersection(self.segment("K", across_l), chord)
        [second] = self.intersection(self.segment("L", across_k), chord)
        answer = self.in_general("equal_length", "segment", self.segment("M", first), self.segment("M", second))
        self.assertTrue(answer["result"], answer)

    def test_a_slider_of_whole_numbers_stays_whole(self) -> None:
        self.run_single("set_parameter", name="n", value=3, min=1, max=10, step=1)
        for name, x, y in (("P", "n", "cos(2*pi*n)"), ("Q", "n+1", "cos(2*pi*n)^2"), ("R", "2*n", "1+0*n")):
            self.ok("create_point", x=x, y=y, name=name)
        self.assertTrue(self.in_general("collinear", "point", "P", "Q", "R")["result"])

    def test_points_on_a_circle_and_sliders_are_moved(self) -> None:
        self.set("a", 1)
        self.ok("create_circle", center_x=1, center_y=1, radius=3, name="c1")
        self.ok("create_point_on_curve", curve_name="c1", parameter="a", name="P")
        for index, angle in enumerate((2, 3, 4)):
            self.ok("create_point_on_curve", curve_name="c1", parameter=angle, name="QRS"[index])
        answer = self.in_general("concyclic", "point", *"PQRS")
        self.assertEqual((answer["result"], answer["moved"][-4:]), (True, ["Q", "R", "S", "a"]), answer)
        self.assertEqual(self.canvas.drawable_manager.parameter_manager.get_parameter("a").value, 1)

    def test_a_special_polygon_is_named_when_the_relation_fails(self) -> None:
        corners = [{"x": x, "y": y} for x, y in ((10, 0), (14, 0), (14, 3), (10, 3))]
        self.ok("create_polygon", vertices=corners, polygon_type="rectangle", name="RSTU")
        points = {(point.x, point.y): point.name for point in self.canvas.get_drawables_by_class_name("Point")}
        diagonals = [
            self.segment(points[(10, 0)], points[(14, 3)]),
            self.segment(points[(14, 0)], points[(10, 3)]),
        ]
        answer = self.in_general("equal_length", "segment", *diagonals)
        self.assertFalse(answer["result"])
        self.assertIn("is of the type rectangle now", answer["explanation"])

    def test_auto_tells_each_relation(self) -> None:
        self.add_midpoints()
        self.canvas.create_segment(0, 0, 0, 3, name="PQ", extra_graphics=False)
        answer = self.in_general("auto", "segment", self.segment("D", "E"), self.segment("A", "F"))
        self.assertTrue(answer["result"], answer)
        self.assertTrue(answer["explanation"].startswith("parallel: holds in general"), answer)
        self.assertEqual(answer["results"], {"parallel": True, "equal_length": True})

    def test_typed_formulas_are_named_and_nothing_checked_is_no_answer(self) -> None:
        for name, formula in (("f", "2*x+4"), ("g", "-x/2+1")):
            self.ok("draw_function", function_string=formula, name=name)
        for name, curve, place in (("P", "f", 1), ("Q", "f", 2), ("R", "g", 3), ("T", "g", 5)):
            self.ok("create_point_on_curve", curve_name=curve, parameter=place, name=name)
        answer = self.in_general("perpendicular", "segment", self.segment("P", "Q"), self.segment("R", "T"))
        self.assertTrue(answer["result"], answer)
        self.assertIn("The formula of f, g was kept.", answer["explanation"])
        found = self.run_single(
            "inspect_relation", operation="auto", objects=["P"], object_types=["point"], in_general=True
        )
        self.assertIsNone(found["in_general"]["result"], found)

    def test_nothing_to_move_and_nothing_found(self) -> None:
        self.ok("draw_function", function_string="x^2", name="f")
        self.ok("draw_tangent_line", curve_name="f", parameter=1)
        self.ok("draw_tangent_line", curve_name="f", parameter=-0.25)
        tangents = [segment.name for segment in self.canvas.get_drawables_by_class_name("Segment")][-2:]
        self.assertIsNone(self.in_general("perpendicular", "segment", *tangents)["result"])
        found = self.run_single(
            "inspect_relation",
            operation="collinear",
            objects=["A", "B", "C"],
            object_types=["point"] * 3,
            in_general=True,
        )
        self.assertEqual((found["result"], found["in_general"]["result"]), (False, False))
