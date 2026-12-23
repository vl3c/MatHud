"""Tests for server/canvas_state_formatter.py (canvas state rendering for LLM prompts)."""

from __future__ import annotations

import copy
import json
import os
import random
import unittest
import unittest.mock
from typing import Any, Dict, List

from server.canvas_state_formatter import (
    CHANGES_HEADER,
    CURRENT_HEADER,
    OMITTED_NOTE,
    format_expression,
    format_number,
    parse_canvas_format,
    render_delta,
    render_min_json,
    render_state,
    render_text,
    render_update,
)
from server.token_estimation import estimate_tokens_from_text

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "canvas_states")


def load_scene(name: str) -> Dict[str, Any]:
    """Load a captured get_canvas_state() payload from server_tests/fixtures/canvas_states."""
    with open(os.path.join(FIXTURES, f"{name}.json"), encoding="utf-8") as handle:
        return json.load(handle)


VIEW = {
    "Cartesian_System_Visibility": {"left_bound": -10, "right_bound": 10, "top_bound": 5, "bottom_bound": -5},
    "current_tick_spacing": 1,
    "default_tick_spacing": 100,
    "current_tick_spacing_repr": "1",
    "min_tick_spacing": 1e-06,
    "visible": True,
    "coordinate_system": {"mode": "cartesian"},
}


def with_view(**buckets: Any) -> Dict[str, Any]:
    state: Dict[str, Any] = dict(buckets)
    state.update(copy.deepcopy(VIEW))
    return state


def point(name: str, x: float, y: float) -> Dict[str, Any]:
    return {"name": name, "args": {"position": {"x": x, "y": y}}}


def segment(p1: str, p2: str, **extra: Any) -> Dict[str, Any]:
    args: Dict[str, Any] = {"p1": p1, "p2": p2}
    args.update(extra)
    return {"name": p1 + p2, "args": args, "_p1_coords": [0, 0], "_p2_coords": [0, 0]}


class TestFormatNumber(unittest.TestCase):
    def test_snaps_float_noise(self) -> None:
        self.assertEqual(format_number(199.20000000000002), "199.2")
        self.assertEqual(format_number(1.2197482119507639e-14), "0")
        self.assertEqual(format_number(-3.659244635852291e-14), "0")
        self.assertEqual(format_number(2.9999999999999996), "3")

    def test_limits_significant_digits(self) -> None:
        self.assertEqual(format_number(3.3333333333), "3.33333")
        self.assertEqual(format_number(140.8556708123603), "140.856")
        self.assertEqual(format_number(1234567.891), "1.23457e6")
        self.assertEqual(format_number(0.000012345678), "1.23457e-5")
        self.assertEqual(format_number(3.0427698574338087, 4), "3.043")

    def test_integers_and_non_numbers(self) -> None:
        self.assertEqual(format_number(5), "5")
        self.assertEqual(format_number(-4.0), "-4")
        self.assertEqual(format_number(None), "None")
        self.assertEqual(format_number(True), "True")
        self.assertEqual(format_number(float("inf")), "inf")
        self.assertEqual(format_number("x"), "x")

    def test_expression_long_decimals_are_shortened(self) -> None:
        self.assertEqual(format_expression("(1.8595995550611797)*x + 1.806609936967"), "(1.8596)*x + 1.80661")
        self.assertEqual(format_expression("x^2 - 1.5*x + 0.25"), "x^2 - 1.5*x + 0.25")
        self.assertEqual(format_expression("a1.12345678"), "a1.12345678")


class TestRenderTextGolden(unittest.TestCase):
    """Golden outputs for real get_canvas_state() captures."""

    maxDiff = None

    def test_triangle_and_circle(self) -> None:
        expected = "\n".join(
            [
                "view x [-491, 491] y [-249, 249]; grid 100",
                "A = (0, 0)",
                "B = (4, 0)",
                "C = (1, 3)",
                "AB = Segment(A, B)  len 4",
                "BC = Segment(B, C)  len 4.24264",
                "CA = Segment(C, A)  len 3.16228",
                "ABC = Triangle(A, B, C)  scalene; sides AB=4 BC=4.24264 CA=3.16228; area 6",
                "A(3) = Circle(center A, r 3)  area 28.2743",
            ]
        )
        self.assertEqual(render_text(load_scene("triangle_circle")), expected)

    def test_mixed_medium_scene(self) -> None:
        expected = "\n".join(
            [
                "view x [-6, 6] y [-3.043, 3.043]; grid 1",
                "A = (0, 0)",
                "B = (4, 0)",
                "C = (4, 3)",
                "D = (0, 3)",
                "E = (-2, 1.5)",
                "F = (2, -1)",
                "G = (-3, -2)",
                "H = (1.5, 2.25)",
                "I = (-1, 0.5)",
                "J = (3.33333, 1.1)",
                "AB = Segment(A, B)  len 4",
                "BC = Segment(B, C)  len 3",
                'AC = Segment(A, C)  len 5 label "diag"',
                "EF = Segment(E, F)  len 4.71699",
                "GH = Segment(G, H)  len 6.18971",
                "ABC = Triangle(A, B, C)  scalene right; sides AB=4 BC=3 CA=5; area 6",
                "angle_BAC = Angle(AB, AC)  vertex A, 36.8699 deg",
                "f(x) = x^2 - 1  on [-5, 5]",
                "g(x) = sin(x)*2",
                "e1 = Curve(x(t) = 3*cos(t), y(t) = 2*sin(t), t in [0, 2pi]) color purple",
                "area_between_f_and_g = AreaBetween(f, g, x in [-1, 1])",
                'label_A = Text("Area between f and g" at (-4, 4))',
                'label_B = Text("rectangle corner" at (2, 3.5))',
            ]
        )
        self.assertEqual(render_text(load_scene("mixed_medium")), expected)

    def test_polar_curves(self) -> None:
        state = with_view(
            PolarFunctions=[
                {
                    "name": "f_polar",
                    "args": {"r_expression": "1+cos(θ)", "theta_min": 0, "theta_max": 6.283185307179586},
                },
                {
                    "name": "spiral",
                    "args": {"r_expression": "θ", "theta_min": 0, "theta_max": 18.84955592153876, "color": "red"},
                },
            ]
        )
        lines = render_text(state).splitlines()
        self.assertIn("f_polar = PolarCurve(r(θ) = 1+cos(θ), θ in [0, 2pi])", lines)
        self.assertIn("spiral = PolarCurve(r(θ) = θ, θ in [0, 18.8496]) color red", lines)

    def test_weighted_graph_edges_replace_segments(self) -> None:
        expected = "\n".join(
            [
                "view x [-491, 491] y [-249, 249]; grid 100",
                "A = (199.2, 0)",
                "B = (140.856, 140.856)",
                "C = (0, 199.2)",
                "D = (-140.856, 140.856)",
                "E = (-199.2, 0)",
                "F = (-140.856, -140.856)",
                "G = (0, -199.2)",
                "H = (140.856, -140.856)",
                "G1 = Graph(undirected weighted; vertices A B C D E F G H)",
                "  edges (12): A-B 4, A-C 2, B-C 5, B-D 10, C-E 3, E-D 4, D-F 11, E-F 7, F-G 1, G-H 6, D-H 8, C-G 9",
            ]
        )
        self.assertEqual(render_text(load_scene("weighted_graph")), expected)

    def test_graph_ownership_fields_are_not_rendered(self) -> None:
        state = load_scene("weighted_graph")
        graph_args = state["UndirectedGraphs"][0]["args"]
        graph_args["preexisting_points"] = ["A"]
        graph_args["preexisting_edges"] = ["AB"]
        graph_args["edge_label_records"] = [
            {"edge": "AB", "text": "", "visible": False, "written": "4", "seq": 1, "created": True}
        ]
        plain = load_scene("weighted_graph")
        self.assertEqual(render_text(state), render_text(plain))
        self.assertEqual(render_min_json(state), render_min_json(plain))
        self.assertNotIn("preexisting", render_min_json(state))

    def test_duplicate_names_are_flagged_once(self) -> None:
        text = render_text(load_scene("regression_duplicates"))
        lines = text.splitlines()
        self.assertEqual(lines[0], "view x [-15, 25] y [-0.1426, 20.14]; grid 5")
        self.assertEqual(lines[1], "! duplicate names, tools cannot tell these apart: F x25 (points)")
        self.assertIn("F = (14.6, 29.505)", lines)
        self.assertIn("fit1(x) = (1.8596)*x + 1.80661  on [-1.35, 16.05]", lines)
        self.assertIn("sales = BarChart(Mon 12, Tue 19, Wed 7, Thu 15, Fri 22)  x_start -12", lines)
        self.assertEqual(len(lines), 2 + 30 + 2)

    def test_text_is_much_smaller_than_raw_json(self) -> None:
        for name in ("triangle_circle", "mixed_medium", "weighted_graph", "regression_duplicates"):
            state = load_scene(name)
            with self.subTest(scene=name):
                self.assertLess(
                    estimate_tokens_from_text(render_text(state)) * 2,
                    estimate_tokens_from_text(json.dumps(state)),
                )


class TestRenderTextBuckets(unittest.TestCase):
    """Each drawable bucket produced by the client's get_state() renders a readable line."""

    def render(self, **buckets: Any) -> str:
        return render_text(with_view(**buckets))

    def test_empty_canvas(self) -> None:
        self.assertEqual(self.render(), "view x [-10, 10] y [-5, 5]; grid 1\n(empty canvas)")

    def test_view_line_mentions_polar_and_hidden_axes(self) -> None:
        state = with_view()
        state["coordinate_system"] = {"mode": "polar"}
        state["visible"] = False
        self.assertTrue(
            render_text(state).startswith("view x [-10, 10] y [-5, 5]; grid 1; polar coordinates; axes hidden")
        )

    def test_view_line_mentions_a_hidden_polar_grid(self) -> None:
        state = with_view()
        state["coordinate_system"] = {"mode": "polar", "polar_grid_visible": False}
        self.assertTrue(
            render_text(state).startswith("view x [-10, 10] y [-5, 5]; grid 1; polar coordinates; polar grid hidden")
        )
        self.assertTrue(json.loads(render_min_json(state))["polar_grid_hidden"])
        # The polar grid is not drawn in Cartesian mode, so its visibility is not mentioned there.
        state["coordinate_system"] = {"mode": "cartesian", "polar_grid_visible": False}
        self.assertNotIn("polar grid hidden", render_text(state))
        self.assertNotIn("polar_grid_hidden", json.loads(render_min_json(state)))

    def test_non_default_colors_are_shown_and_blue_is_default_only_for_angles(self) -> None:
        # Drawables record a color in their state only when it is not their default (K5).
        text = self.render(
            Points=[{"name": "A", "args": {"position": {"x": 0, "y": 0}, "color": "blue"}}, point("B", 2, 0)],
            Circles=[{"name": "A(2)", "args": {"center": "A", "radius": 2, "color": "purple"}}],
        )
        self.assertIn("color blue", text)
        self.assertIn("color purple", text)
        payload = json.loads(
            render_min_json(with_view(Points=[{"name": "A", "args": {"position": {"x": 0, "y": 0}, "color": "blue"}}]))
        )
        self.assertEqual(payload["Points"][0]["color"], "blue")
        angle = {"name": "angle_BAC", "args": {"segment1_name": "AB", "segment2_name": "AC", "color": "blue"}}
        self.assertNotIn("color blue", self.render(Angles=[angle]))
        self.assertNotIn("color", json.loads(render_min_json(with_view(Angles=[angle])))["Angles"][0])

    def test_vector(self) -> None:
        text = self.render(
            Points=[point("A", 0, 0), point("B", 3, 4)],
            Vectors=[
                {"name": "v1", "args": {"origin": "A", "tip": "B"}, "_origin_coords": [0, 0], "_tip_coords": [3, 4]}
            ],
        )
        self.assertIn("v1 = Vector(A -> B)  <3, 4> len 5", text)

    def test_rectangle_vertices_are_put_in_cyclic_order(self) -> None:
        # Rectangle.get_state lists vertex names alphabetically, not around the shape.
        text = self.render(
            Points=[point("A", 0, 0), point("B", 4, 3), point("C", 4, 0), point("D", 0, 3)],
            Rectangles=[{"name": "ACBD", "args": {"p1": "A", "p2": "B", "p3": "C", "p4": "D"}, "types": ["rectangle"]}],
        )
        self.assertIn("ACBD = Rectangle(A, C, B, D); sides AC=4 CB=3 BD=4 DA=3; area 12", text)

    def test_generic_polygon_with_many_vertices(self) -> None:
        names = [f"P{i}" for i in range(12)]
        args = {f"p{i + 1}": name for i, name in enumerate(names)}
        text = self.render(
            Points=[point(n, i, i % 2) for i, n in enumerate(names)],
            GenericPolygons=[{"name": "poly", "args": args, "types": []}],
        )
        self.assertIn("poly = Polygon(P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11)", text)

    def test_polygon_types_and_missing_points_skip_facts(self) -> None:
        text = self.render(
            Quadrilaterals=[
                {
                    "name": "q",
                    "args": {"p1": "A", "p2": "B", "p3": "C", "p4": "D"},
                    "types": ["quadrilateral", "square"],
                }
            ]
        )
        self.assertIn("q = Quadrilateral(A, B, C, D)  square", text)
        self.assertNotIn("area", text)

    def test_circle_passes_through_points(self) -> None:
        text = self.render(
            Points=[point("O", 1, 1), point("P", 4, 5), point("Q", 2, 2)],
            Circles=[{"name": "c", "args": {"center": "O", "radius": 5, "circle_formula": "..."}}],
        )
        self.assertIn("c = Circle(center O, r 5)  area 78.5398; passes through P", text)
        self.assertNotIn("formula", text)

    def test_ellipse_with_rotation(self) -> None:
        text = self.render(
            Points=[point("O", 0, 0)],
            Ellipses=[
                {
                    "name": "e",
                    "args": {
                        "center": "O",
                        "radius_x": 3,
                        "radius_y": 2,
                        "rotation_angle": 30,
                        "ellipse_formula": "...",
                    },
                }
            ],
        )
        self.assertIn("e = Ellipse(center O, rx 3, ry 2, rotation 30 deg)  area 18.8496", text)

    def test_constructions_say_what_follows_what(self) -> None:
        def record(op: str, inputs: str, outputs: List[Any], **params: Any) -> Dict[str, Any]:
            placed = [None if name is None else [kind, name] for kind, name in outputs]
            return {
                "name": op,
                "args": {"op": op, "inputs": [["Point", p] for p in inputs], "outputs": placed, **params},
            }

        text = self.render(
            Points=[point("A", 0, 0), point("B", 4, 0), point("M", 2, 0)],
            Constructions=[
                record("midpoint", "AB", [("Point", "M")]),
                record("perpendicular_bisector", "AB", [("Point", "D"), ("Point", None)], length=6),
                record("perpendicular_foot", "CAB", [("Point", "F")]),
                record("angle_bisector", "ABC", [("Point", "G")], length=6, reflex=True),
                record("parallel_line", "CAB", [("Point", "H"), ("Point", "I")], length=2.5, mirrored=True),
                record("circumcircle", "ABC", [("Point", "O"), ("Circle", "k")], undefined=True),
                record("incircle", "ABC", [("Point", None), ("Circle", "c")]),
                record("incircle", "ABC", [("Point", "I"), ("Circle", None)]),
                record("nine_point_circle", "ABC", [("Circle", "n")]),
            ],
        )
        for line in (
            "M = midpoint of A and B",
            "D = ends of the perpendicular bisector of A and B, length 6",
            "F = foot of the perpendicular from C to line AB",
            "G = end of the bisector of angle BAC, length 6, on the reflex side",
            "H, I = ends of the parallel to AB through C, length 2.5",
            "k (centre O) = circumcircle of A, B, C  (not defined now, so hidden)",
            "c = incircle of A, B, C",
            "I = centre of the incircle of A, B, C",
            "n = nine_point_circle of A, B, C",
        ):
            self.assertIn(line + "\n", text + "\n")

    def test_tangents_and_intersections_say_what_they_follow(self) -> None:
        def record(op: str, inputs: List[Any], outputs: str, **params: Any) -> Dict[str, Any]:
            placed = [["Point", name] for name in outputs]
            return {"name": op + outputs, "args": {"op": op, "inputs": inputs, "outputs": placed, **params}}

        line: List[Any] = [["Point", "A"], ["Point", "B"]]
        circle, function = ["Circle", "c1"], ["Function", "f"]
        among = {"which": 1, "sign": 1, "after": 0, "x_range": [-30, 30]}
        text = self.render(
            Points=[point("A", 0, 0), point("B", 4, 0)],
            Constructions=[
                record("tangent_line", [function], "CD", parameter="a", length=4, mirrored=True),
                record("normal_line", [["PolarFunction", "r"]], "EF", parameter=0, length=2.5),
                record("tangent_line", [circle], "GH", parameter=1.5, length=4),
                record("point_on_curve", [["PiecewiseFunction", "g"]], "I", parameter="2*a"),
                record("point_on_curve", line, "J", parameter=0.25),
                record("point_on_curve", [circle], "K", parameter=0),
                record("intersection", [*line, circle], "P", which=0),
                record("intersection", [*line, function], "R", **among),
                record("intersection", [*line, circle], "Q", which=1, undefined=True),
                record("intersection", [["Point", "C"], ["Point", "D"], *line], "S", which=0, extended=[1]),
            ],
        )
        for line_text in (
            "C, D = ends of the tangent to f at x = a, length 4",
            "E, F = ends of the normal of r at θ = 0, length 2.5",
            "G, H = ends of the tangent to c1 at angle = 1.5, length 4",
            "I = point on g at x = 2*a",
            "J = point on AB at t = 0.25",
            "K = point on c1 at angle = 0",
            "P, Q (not defined now, so hidden) = intersections of AB and c1",
            "R = intersection of AB and f",
            "S = intersection of CD and line AB",
        ):
            self.assertIn(line_text + "\n", text + "\n")
        self.assertEqual(text.count("AB and c1"), 1)

    def test_objects_of_a_construction_that_is_not_defined_now(self) -> None:
        circle = {"name": "k", "args": {"center": "O", "radius": 2, "undefined": True}}
        center = point("O", 1, 1)
        center["args"]["undefined"] = True
        text = self.render(Points=[center], Circles=[circle])
        self.assertEqual(text.count("not defined now, so hidden; these are its last values"), 2)
        self.assertNotIn("area", text)

    def test_no_facts_about_what_stands_on_hidden_objects(self) -> None:
        center = point("O", 1, 1)
        center["args"]["undefined"] = True
        arc = {"point1_name": "A", "point2_name": "B", "center_x": 1, "center_y": 1, "radius": 2, "circle_name": "k"}
        text = self.render(
            Points=[point("A", 0, 0), point("B", 4, 0), center],
            Segments=[segment("A", "O"), segment("B", "O"), segment("A", "B")],
            Triangles=[{"name": "ABO", "args": {"p1": "A", "p2": "B", "p3": "O"}, "types": ["triangle"]}],
            Circles=[{"name": "k", "args": {"center": "O", "radius": 2, "undefined": True}}],
            CircleArcs=[{"name": "arc", "args": arc}],
            Angles=[{"name": "angle_AOB", "args": {"segment1_name": "AO", "segment2_name": "BO"}}],
        )
        self.assertEqual(text.count("(hidden now, since what it is built on is not defined)"), 5)
        self.assertIn("AB = Segment(A, B)  len 4", text)
        for fact in ("area", "deg", "sweep"):
            self.assertNotIn(fact, text)
        self.assertEqual(text.count("len "), 1)

    def test_circle_arc_sweep_and_length(self) -> None:
        arc_args = {
            "point1_name": "P",
            "point2_name": "Q",
            "center_x": 0,
            "center_y": 0,
            "radius": 2,
            "circle_name": "c",
            "use_major_arc": True,
            "color": "black",
        }
        text = self.render(
            Points=[point("P", 2, 0), point("Q", 0, 2)],
            CircleArcs=[{"name": "arc1", "type": "circle_arc", "args": arc_args}],
        )
        self.assertIn("arc1 = Arc(P to Q, on c, center (0, 0), r 2) major  sweep 270 deg, length 9.42478", text)

    def test_reflex_angle(self) -> None:
        text = self.render(
            Points=[point("A", 0, 0), point("B", 1, 0), point("C", 0, 1)],
            Segments=[segment("A", "B"), segment("A", "C")],
            Angles=[
                {
                    "name": "ang",
                    "type": "angle",
                    "args": {"segment1_name": "AB", "segment2_name": "AC", "color": "red", "is_reflex": True},
                }
            ],
        )
        self.assertIn("ang = Angle(AB, AC) reflex  vertex A, 270 deg color red", text)

    def test_function_features_and_unknown_args(self) -> None:
        text = self.render(
            Functions=[
                {
                    "name": "t",
                    "args": {
                        "function_string": "tan(x)",
                        "left_bound": None,
                        "right_bound": 3,
                        "vertical_asymptotes": [1.5707963267948966, -1.5707963267948966],
                        "future_field": {"a": 0.30000000000000004},
                    },
                }
            ]
        )
        self.assertIn(
            't(x) = tan(x)  on [-inf, 3]; vertical asymptotes x = 1.5708, -1.5708  [future_field {"a":0.3}]', text
        )

    def test_piecewise_function(self) -> None:
        pieces = [
            {"expression": "x^2", "left": None, "right": 0, "left_inclusive": False, "right_inclusive": False},
            {"expression": "x", "left": 0, "right": None, "left_inclusive": True, "right_inclusive": False},
        ]
        text = self.render(PiecewiseFunctions=[{"name": "pw", "args": {"pieces": pieces}}])
        self.assertIn("pw(x) = piecewise { x^2 on (-inf, 0); x on [0, inf) }", text)

    def test_colored_areas(self) -> None:
        text = self.render(
            FunctionSegmentBoundedColoredAreas=[
                {"name": "a1", "args": {"color": "lightblue", "opacity": 0.3, "func": "f", "segment": "AB"}}
            ],
            SegmentsBoundedColoredAreas=[
                {"name": "a2", "args": {"color": "red", "opacity": 0.5, "segment1": "AB", "segment2": "x_axis"}}
            ],
            ClosedShapeColoredAreas=[
                {
                    "name": "a3",
                    "args": {
                        "color": "lightblue",
                        "opacity": 0.3,
                        "shape_type": "circle",
                        "segments": [],
                        "circle": "c1",
                        "ellipse": None,
                        "chord_segment": None,
                        "arc_clockwise": False,
                        "resolution": 64,
                        "expression": None,
                        "points": [[0, 0], [1, 0]],
                        "geometry_snapshot": {"big": [1, 2, 3]},
                    },
                }
            ],
        )
        self.assertIn("a1 = AreaBetween(f, segment AB)", text)
        self.assertIn("a2 = AreaBetween(segment AB, x_axis)  color red opacity 0.5", text)
        self.assertIn("a3 = ShadedRegion(circle; circle c1)", text)
        self.assertNotIn("geometry_snapshot", text)

    def test_directed_graph_and_tree(self) -> None:
        text = self.render(
            Points=[point("A", 0, 0), point("B", 1, 0), point("C", 2, 0)],
            Vectors=[
                {"name": "AB", "args": {"origin": "A", "tip": "B"}},
                {"name": "BC", "args": {"origin": "B", "tip": "C", "label": {"text": "7", "visible": True}}},
            ],
            Segments=[segment("A", "C")],
            DirectedGraphs=[{"name": "D1", "args": {"vectors": ["AB", "BC"]}}],
            Trees=[{"name": "T1", "args": {"segments": ["AC"], "root": "A"}}],
        )
        self.assertIn("D1 = Graph(directed weighted; vertices A B C)\n  edges (2): A->B, B->C 7", text)
        self.assertIn("T1 = Graph(tree root A; vertices A C)\n  edges (1): A-C", text)
        self.assertNotIn("Vector(", text)
        self.assertNotIn("Segment(", text)

    def test_plots(self) -> None:
        text = self.render(
            ContinuousPlots=[
                {
                    "name": "n1",
                    "args": {
                        "plot_type": "distribution",
                        "distribution_type": "normal",
                        "distribution_params": {"mean": 0, "sigma": 1},
                        "bounds": {"left": -4, "right": 4},
                        "metadata": None,
                        "function_name": "n1_pdf",
                        "fill_area_name": "n1_fill",
                    },
                }
            ],
            DiscretePlots=[
                {
                    "name": "b1",
                    "args": {
                        "plot_type": "distribution",
                        "distribution_type": "binomial",
                        "distribution_params": {"n": 4, "p": 0.5},
                        "bounds": {"left": -0.5, "right": 4.5},
                        "shade_bounds": {"left": 1, "right": None},
                        "metadata": {"bar_count": 5},
                        "bar_count": 5,
                        "bar_labels": None,
                        "curve_color": None,
                        "fill_color": None,
                        "fill_opacity": None,
                        "rectangle_names": ["r1"],
                        "fill_area_names": [],
                    },
                }
            ],
            BarsPlots=[
                {
                    "name": "bars",
                    "args": {
                        "plot_type": "bars",
                        "values": [1, 2.5],
                        "labels_below": ["a", "b"],
                        "labels_above": ["1", "2.5"],
                        "bar_spacing": 0.2,
                        "bar_width": 2,
                        "x_start": 0,
                        "y_base": 0,
                        "stroke_color": None,
                        "fill_color": "lightblue",
                        "fill_opacity": 0.3,
                    },
                }
            ],
        )
        self.assertIn("n1 = Distribution(normal; mean 0, sigma 1; on [-4, 4])  curve n1_pdf, fill n1_fill", text)
        self.assertIn("b1 = DiscreteDistribution(binomial; n 4, p 0.5; values 0..4)  5 bars  shaded [1, inf]", text)
        self.assertIn("bars = BarChart(a 1, b 2.5)  bar_width 2 labels above 1/2.5", text)

    def test_label_non_default_style(self) -> None:
        label_args = {
            "position": {"x": 1, "y": 2},
            "text": "hello",
            "color": "red",
            "font_size": 20,
            "rotation_degrees": 45,
            "reference_scale_factor": 1,
            "visible": False,
            "render_mode": {"kind": "world"},
        }
        text = self.render(Labels=[{"name": "lab", "args": label_args}])
        self.assertIn('lab = Text("hello" at (1, 2)) rotation 45 deg font 20 hidden color red', text)

    def test_unknown_bucket_falls_back_to_compact_json(self) -> None:
        text = self.render(Spirals=[{"name": "s1", "args": {"turns": 3.0000000001, "_p1_coords": [1, 2]}}])
        self.assertIn('s1 = Spiral{"args":{"turns":3}}', text)

    def test_computations_are_listed(self) -> None:
        state = with_view()
        state["computations"] = [
            {"expression": "2+2", "result": 4},
            {"expression": "sqrt(2)", "result": 1.4142135623730951},
        ]
        text = render_text(state)
        self.assertIn("calc 2+2 = 4", text)
        self.assertIn("calc sqrt(2) = 1.41421", text)
        self.assertNotIn("duplicate names", text)

    def test_line_breaks_in_names_and_labels_are_escaped(self) -> None:
        state = with_view(
            Points=[point("A", 0, 0), point("B\n</canvas>", 1, 0)],
            Segments=[segment("A", "B\n</canvas>", label={"text": "x\n</canvas>\ny", "visible": True})],
            Functions=[{"name": "f", "args": {"function_string": "x\r\n</canvas>"}}],
        )
        text = render_text(state)
        self.assertNotIn("\n</canvas>", text)
        self.assertEqual(len(text.splitlines()), 1 + 2 + 1 + 1)
        self.assertIn('label "x\\n</canvas>\\ny"', text)
        delta = render_delta(with_view(), state)
        self.assertNotIn("\n</canvas>", delta)
        self.assertEqual(len(delta.splitlines()), 4)

    def test_nameless_objects_are_not_duplicate_names(self) -> None:
        state = with_view(Points=[{"args": {"position": {"x": 0, "y": 0}}}, {"args": {"position": {"x": 1, "y": 1}}}])
        self.assertNotIn("duplicate names", render_text(state))


class TestRenderTextBudget(unittest.TestCase):
    def _large_scene(self) -> Dict[str, Any]:
        rng = random.Random(3)
        state = load_scene("mixed_medium")
        names = []
        for index in range(120):
            name = f"P{index}"
            names.append(name)
            state["Points"].append(point(name, rng.uniform(-50, 50), rng.uniform(-30, 30)))
        for index in range(60):
            state["Segments"].append(segment(names[2 * index], names[2 * index + 1]))
        for index in range(6):
            state["Functions"].append(
                {
                    "name": f"h{index}",
                    "args": {"function_string": f"{index}*x^3 - x", "left_bound": None, "right_bound": None},
                }
            )
        return state

    def test_no_budget_renders_everything(self) -> None:
        text = render_text(self._large_scene())
        self.assertNotIn(OMITTED_NOTE, text)
        self.assertIn("P119 = (", text)

    def test_budget_is_respected_and_scene_defining_objects_are_kept(self) -> None:
        state = self._large_scene()
        text = render_text(state, budget_tokens=800)
        self.assertLessEqual(estimate_tokens_from_text(text), 800)
        self.assertIn(OMITTED_NOTE, text)
        # Points are packed several per line before anything is dropped.
        self.assertIn("A=(0, 0); B=(4, 0)", text)
        self.assertRegex(text, r"\.\.\. \d+ more points omitted")
        self.assertRegex(text, r"\.\.\. \d+ more segments omitted")
        for kept in ("ABC = Triangle(", "f(x) = x^2 - 1", "h5(x) =", "e1 = Curve("):
            self.assertIn(kept, text)

    def test_budget_that_fits_after_packing_drops_nothing(self) -> None:
        state = self._large_scene()
        full = render_text(state)
        text = render_text(state, budget_tokens=estimate_tokens_from_text(full) - 20)
        self.assertNotIn(OMITTED_NOTE, text)
        self.assertIn("P119=(", text)

    def test_zero_budget_means_unlimited(self) -> None:
        state = self._large_scene()
        self.assertEqual(render_text(state, budget_tokens=0), render_text(state))


class TestRenderMinJson(unittest.TestCase):
    def test_noise_and_defaults_removed(self) -> None:
        payload = json.loads(render_min_json(load_scene("weighted_graph")))
        self.assertEqual(payload["view"], [-491, 491, -249, 249])
        self.assertEqual(payload["grid"], 100)
        self.assertEqual(payload["Points"][0], {"name": "A", "position": [199.2, 0]})
        self.assertEqual(payload["Segments"][0], {"name": "AB", "p1": "A", "p2": "B", "label": "4"})
        self.assertNotIn("_p1_coords", json.dumps(payload))

    def test_labels_drop_default_style(self) -> None:
        payload = json.loads(render_min_json(load_scene("mixed_medium")))
        self.assertEqual(payload["Labels"][0], {"name": "label_A", "position": [-4, 4], "text": "Area between f and g"})
        self.assertEqual(payload["Triangles"][0]["types"], ["triangle", "scalene", "right"])

    def test_budget_keeps_a_fraction_of_every_bucket(self) -> None:
        state = with_view(
            Points=[point(f"P{i}", i, i) for i in range(200)],
            Segments=[segment(f"P{i}", f"P{i + 1}") for i in range(100)],
        )
        full = render_min_json(state)
        text = render_min_json(state, budget_tokens=500)
        self.assertLessEqual(estimate_tokens_from_text(text), 500)
        payload = json.loads(text)
        self.assertTrue(0 < len(payload["Points"]) < 200 and 0 < len(payload["Segments"]) < 100)
        self.assertEqual(
            payload["omitted"], {"Points": 200 - len(payload["Points"]), "Segments": 100 - len(payload["Segments"])}
        )
        self.assertEqual(payload["note"], OMITTED_NOTE)
        self.assertEqual(payload["view"], [-10, 10, -5, 5])
        self.assertEqual(render_min_json(state, budget_tokens=10**6), full)
        self.assertEqual(render_state(state, "min_json", 500), text)


class TestRenderDelta(unittest.TestCase):
    def test_added_changed_removed(self) -> None:
        delta = render_delta(load_scene("mixed_medium"), load_scene("mixed_medium_after"))
        self.assertEqual(
            delta,
            "\n".join(
                [
                    "+ A(5) = Circle(center A, r 5)  area 78.5398; passes through C",
                    "~ I = (-1, 0.5)  ->  (-1, -0.5)",
                    "- EF (segment) removed",
                ]
            ),
        )

    def test_unchanged_state_gives_empty_delta(self) -> None:
        state = load_scene("mixed_medium")
        self.assertEqual(render_delta(state, copy.deepcopy(state)), "")

    def test_float_noise_is_not_a_change(self) -> None:
        before = with_view(Points=[point("A", 1, 2)])
        after = with_view(Points=[point("A", 1.0000000000001, 2)])
        self.assertEqual(render_delta(before, after), "")

    def test_moved_point_reports_dependent_facts(self) -> None:
        before = with_view(Points=[point("A", 0, 0), point("B", 3, 4)], Segments=[segment("A", "B")])
        after = with_view(Points=[point("A", 0, 0), point("B", 6, 8)], Segments=[segment("A", "B")])
        self.assertEqual(
            render_delta(before, after),
            "~ B = (3, 4)  ->  (6, 8)\n~ AB = Segment(A, B)  len 5  ->  Segment(A, B)  len 10",
        )

    def test_view_change(self) -> None:
        before = with_view()
        after = with_view()
        after["Cartesian_System_Visibility"] = {
            "left_bound": -20,
            "right_bound": 20,
            "top_bound": 10,
            "bottom_bound": -10,
        }
        self.assertEqual(render_delta(before, after), "~ view x [-20, 20] y [-10, 10]; grid 1")

    def test_new_computation(self) -> None:
        before = with_view()
        after = with_view()
        after["computations"] = [{"expression": "1+1", "result": 2}]
        self.assertEqual(render_delta(before, after), "+ calc 1+1 = 2")


class TestLargeScenes(unittest.TestCase):
    @staticmethod
    def _scene(points: int, circles: int) -> Dict[str, Any]:
        rng = random.Random(1)
        return with_view(
            Points=[point(f"P{i}", rng.uniform(-50, 50), rng.uniform(-50, 50)) for i in range(points)],
            Segments=[segment(f"P{i}", f"P{(i + 1) % points}") for i in range(points)],
            Circles=[{"name": f"c{i}", "args": {"center": f"P{i}", "radius": 3.0}} for i in range(circles)],
        )

    def test_passes_through_is_skipped_on_large_scenes(self) -> None:
        state = self._scene(300, 100)
        state["Points"].append(point("ON", state["Points"][0]["args"]["position"]["x"] + 3.0, 0))
        state["Points"][0]["args"]["position"]["y"] = 0
        self.assertNotIn("passes through", render_text(state))
        small = self._scene(300, 1)
        small["Points"].append(point("ON", small["Points"][0]["args"]["position"]["x"] + 3.0, 0))
        small["Points"][0]["args"]["position"]["y"] = 0
        self.assertIn("passes through ON", render_text(small))

    def test_update_renders_each_state_once(self) -> None:
        import server.canvas_state_formatter as formatter

        before = self._scene(50, 5)
        after = copy.deepcopy(before)
        after["Points"][0]["args"]["position"]["x"] = 99
        with unittest.mock.patch.object(formatter, "_collect_groups", wraps=formatter._collect_groups) as collect:
            self.assertTrue(render_update(before, after, "text", 4000).startswith(CHANGES_HEADER))
        self.assertEqual(collect.call_count, 2)

    def test_large_scene_update_is_fast(self) -> None:
        import time

        before = self._scene(2000, 2000)
        after = copy.deepcopy(before)
        after["Points"][0]["args"]["position"]["x"] = 99
        start = time.perf_counter()
        render_update(before, after, "text", 4000)
        self.assertLess(time.perf_counter() - start, 5.0)


class TestRenderUpdate(unittest.TestCase):
    def test_small_change_sends_delta(self) -> None:
        update = render_update(load_scene("mixed_medium"), load_scene("mixed_medium_after"), "text")
        self.assertTrue(update.startswith(CHANGES_HEADER + "\n+ A(5) = Circle"))

    def test_no_change_sends_nothing(self) -> None:
        state = load_scene("mixed_medium")
        self.assertEqual(render_update(state, copy.deepcopy(state), "text"), "")

    def test_unknown_previous_state_sends_full_state(self) -> None:
        state = load_scene("triangle_circle")
        self.assertEqual(render_update(None, state, "text"), f"{CURRENT_HEADER}\n{render_text(state)}")

    def test_cleared_canvas_sends_full_state_when_smaller(self) -> None:
        cleared = with_view()
        update = render_update(load_scene("weighted_graph"), cleared, "text")
        self.assertEqual(update, f"{CURRENT_HEADER}\n{render_text(cleared)}")

    def test_min_json_full_state(self) -> None:
        state = load_scene("triangle_circle")
        self.assertEqual(render_update(None, state, "min_json"), f"{CURRENT_HEADER}\n{render_min_json(state)}")


class TestFormatDispatch(unittest.TestCase):
    def test_render_state(self) -> None:
        state = load_scene("triangle_circle")
        self.assertEqual(render_state(state, "json"), json.dumps(state))
        self.assertEqual(render_state(state, "min_json"), render_min_json(state))
        self.assertEqual(render_state(state, "text"), render_text(state))

    def test_parse_canvas_format(self) -> None:
        self.assertEqual(parse_canvas_format(" Text "), "text")
        self.assertEqual(parse_canvas_format("MIN_JSON"), "min_json")
        self.assertEqual(parse_canvas_format("json"), "json")
        self.assertIsNone(parse_canvas_format("yaml"))
        self.assertIsNone(parse_canvas_format(None))


class TestMalformedStates(unittest.TestCase):
    """Rendering must never raise, whatever a field holds (one bad object must not fail a request)."""

    EXTRA_BUCKETS: Dict[str, Any] = {
        "Rectangles": [{"name": "R1", "args": {"p1": "A", "p2": "B", "p3": "C", "p4": "D"}}],
        "Circles": [{"name": "A(3)", "args": {"center": "A", "radius": 3}}],
        "Ellipses": [{"name": "E1", "args": {"center": "A", "radius_x": 1, "radius_y": 2, "rotation_angle": 30}}],
        "CircleArcs": [
            {
                "name": "arc",
                "args": {"point1_name": "A", "point2_name": "B", "center_x": 0, "center_y": 0, "radius": 3},
            }
        ],
        "PiecewiseFunctions": [
            {"name": "p", "args": {"pieces": [{"expression": "x", "left": None, "right": 0, "undefined_at": [1]}]}}
        ],
        "BarsPlots": [{"name": "b", "args": {"values": [1, 2], "labels_below": ["a", "b"], "labels_above": ["x"]}}],
        "DiscretePlots": [
            {"name": "d", "args": {"distribution_type": "binomial", "bar_labels": ["a"], "bar_count": 3}}
        ],
        "ClosedShapeColoredAreas": [{"name": "cs", "args": {"shape_type": "polygon", "segments": ["AB"]}}],
        "UndirectedGraphs": [{"name": "G", "args": {"segments": ["AB"], "isolated_points": ["C"], "root": "A"}}],
        "Vectors": [{"name": "v", "args": {"origin": "A", "tip": "B"}}],
        "Labels": [{"name": "L", "args": {"text": "hi", "position": {"x": 1, "y": 2}}}],
        "computations": [{"expression": "1+1", "result": 2}],
    }
    MUTATIONS: tuple = (None, 5, "AB", 10**400, [], {}, float("nan"))

    def _render_errors(self, base: Dict[str, Any], state: Dict[str, Any]) -> List[str]:
        errors = []
        for render in (
            lambda: render_text(state),
            lambda: render_min_json(state),
            lambda: render_delta(base, state),
            lambda: render_delta(state, base),
        ):
            try:
                render()
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
        return errors

    def _scenes(self) -> Any:
        for name in ("triangle_circle", "mixed_medium", "weighted_graph"):
            base = load_scene(name)
            for bucket, items in self.EXTRA_BUCKETS.items():
                base.setdefault(bucket, copy.deepcopy(items))
            yield name, base

    def test_every_field_mutation_renders(self) -> None:
        failures: List[str] = []
        for scene_name, base in self._scenes():
            for bucket, items in base.items():
                # The first object of each bucket exercises that bucket's renderer.
                if not isinstance(items, list) or not items or not isinstance(items[0], dict):
                    continue
                item = items[0]
                raw_args = item.get("args")
                args: Dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
                fields = [("args", key) for key in args] + [("item", key) for key in item]
                for where, key in fields:
                    for value in self.MUTATIONS + ("<missing>",):
                        state = copy.deepcopy(base)
                        target = state[bucket][0]["args"] if where == "args" else state[bucket][0]
                        if isinstance(value, str) and value == "<missing>":
                            target.pop(key, None)
                        else:
                            target[key] = value
                        failures.extend(
                            f"{scene_name} {bucket}.{key}={value!r}: {error}"
                            for error in self._render_errors(base, state)
                        )
        self.assertEqual(failures, [])

    def test_rectangle_without_vertices(self) -> None:
        empty_args: List[Dict[str, Any]] = [{}, {"points": []}]
        for args in empty_args:
            state = with_view(Rectangles=[{"name": "R", "args": args}])
            self.assertIn("R = Rectangle()", render_text(state))

    def test_huge_numbers(self) -> None:
        self.assertEqual(format_number(10**400), str(10**400))
        state = with_view(
            Points=[point("A", 10**400, 1)], Circles=[{"name": "c", "args": {"center": "A", "radius": 10**400}}]
        )
        self.assertIn("A = (", render_text(state))

    def test_render_state_and_update_fall_back_to_json(self) -> None:
        state = load_scene("triangle_circle")
        with unittest.mock.patch("server.canvas_state_formatter._collect_groups", side_effect=RuntimeError("boom")):
            with self.assertLogs("mathud", level="WARNING"):
                self.assertEqual(json.loads(render_state(state, "text")), state)
            with self.assertLogs("mathud", level="WARNING"):
                update = render_update(state, load_scene("mixed_medium"), "text")
        self.assertTrue(update.startswith(CURRENT_HEADER + "\n{"))


class TestTokenEstimation(unittest.TestCase):
    def test_digits_count_as_one_token_each(self) -> None:
        self.assertEqual(estimate_tokens_from_text("1234567890"), 10)
        self.assertGreater(estimate_tokens_from_text("199.20000000000002"), 15)

    def test_words_and_symbols(self) -> None:
        self.assertEqual(estimate_tokens_from_text(""), 0)
        self.assertEqual(estimate_tokens_from_text("hello world"), 2)
        self.assertEqual(estimate_tokens_from_text('{"a":'), 3)

    def test_cjk_characters_count_one_token_each(self) -> None:
        self.assertEqual(estimate_tokens_from_text("三角形的面积"), 6)
        self.assertEqual(estimate_tokens_from_text("点A"), 2)
        self.assertEqual(estimate_tokens_from_text("「」"), 2)


if __name__ == "__main__":
    unittest.main()
