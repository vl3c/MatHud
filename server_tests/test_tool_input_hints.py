"""What the drawing tools say about input they cannot use."""

from __future__ import annotations

import unittest
from typing import Any
from unittest.mock import MagicMock

from server_tests import client_renderer  # noqa: F401  (browser stub, so the client imports)
from expressions.syntax_hints import not_a_function_hint, syntax_hint
from tools.function_registry import FunctionRegistry
from view.canvas import Canvas


class TestSyntaxHint(unittest.TestCase):
    def test_names_what_to_change(self) -> None:
        for expression, part in (
            ("y = x**2", "only the right-hand side"),
            ("f(x) = x**2", "only the right-hand side"),
            ("(x+1", "1 opened and 0 closed"),
            ("x+1)", "0 opened and 1 closed"),
            ("x**", "after the last '^'"),
            ("x**2+", "after the last '+'"),
            ("sin x", "as in sin(x)"),
            ("2*ln x + 1", "as in ln(x)"),
            ("sin 2*x", "as in sin(x)"),
            ("2*x sin(x)", "Write products with *"),
            ("(x+1) (x+2)", "Write products with *"),
        ):
            with self.subTest(expression=expression):
                self.assertIn(part, syntax_hint(expression))

    def test_says_nothing_without_a_known_mistake(self) -> None:
        for expression in ("", "x <= 2 @", "x..2"):
            with self.subTest(expression=expression):
                self.assertEqual(syntax_hint(expression), "")

    def test_call_of_something_that_is_no_function(self) -> None:
        self.assertIn("'x' is not a function", not_a_function_hint("x"))
        self.assertIn("A number or bracket", not_a_function_hint(""))


class TestRefusedShapes(unittest.TestCase):
    def setUp(self) -> None:
        self.canvas = Canvas(500, 500, draw_enabled=False)
        self.tools = FunctionRegistry.get_available_functions(self.canvas, MagicMock())

    def _refusal(self, tool: str, **arguments: Any) -> str:
        with self.assertRaises(ValueError) as context:
            self.tools[tool](**arguments)
        self.assertEqual(self.canvas.get_drawables(), [])
        return str(context.exception)

    def test_equation_of_a_function(self) -> None:
        self.assertIn("right-hand side", self._refusal("draw_function", function_string="y = x^2", name="f"))

    def test_product_read_as_a_call(self) -> None:
        self.assertIn("products with *", self._refusal("draw_function", function_string="2x(x+1)", name="f"))

    def test_unknown_color_of_a_function(self) -> None:
        message = self._refusal("draw_function", function_string="x", name="f", color="notacolor")
        self.assertEqual(message, "Invalid CSS color: notacolor")
        for color in ("#ff000080", "grey", "DarkGrey", "transparent", "rgb(1, 2, 3)", "RGB(1, 2, 3)"):
            self.tools["draw_function"](function_string="x", name="f", color=color)

    def test_saved_function_with_an_unknown_color_loads(self) -> None:
        function = self.canvas.drawable_manager.function_manager.draw_function("x^2", "f", color="Light Blue")
        self.assertEqual(function.color, "Light Blue")

    def test_vector_without_length(self) -> None:
        self.assertIn("zero-length", self._refusal("create_vector", origin_x=1, origin_y=2, tip_x=1, tip_y=2))

    def test_polygon_without_area(self) -> None:
        for vertices in ([(0, 0), (1, 1), (2, 2)], [(0.1, 0.3), (0.2, 0.6), (0.3, 0.9)], [(1, 1), (1, 1), (1, 1)]):
            with self.subTest(vertices=vertices):
                points = [{"x": x, "y": y} for x, y in vertices]
                self.assertIn("on one line", self._refusal("create_polygon", vertices=points, polygon_type="triangle"))

    def test_managers_still_build_flat_shapes_for_saved_canvases(self) -> None:
        self.canvas.create_vector(1, 1, 1, 1)
        self.canvas.create_polygon([(0, 0), (1, 1), (2, 2)], polygon_type="triangle")
        names = {drawable.get_class_name() for drawable in self.canvas.get_drawables()}
        self.assertTrue({"Vector", "Triangle"} <= names)

    def test_thin_and_tiny_triangles_are_drawn(self) -> None:
        for vertices in ([(0, 0), (100, 0), (50, 0.001)], [(1000, 0), (1000.001, 0), (1000, 0.001)]):
            with self.subTest(vertices=vertices):
                points = [{"x": x, "y": y} for x, y in vertices]
                self.assertEqual(self.tools["create_polygon"](vertices=points).get_class_name(), "Triangle")


if __name__ == "__main__":
    unittest.main()
