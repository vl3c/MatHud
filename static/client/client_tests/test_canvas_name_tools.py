"""The math tools reading f(x) of a plotted function and A.x of a point, on a real canvas.

The reading rules and refusals are covered by pytest in server_tests/test_canvas_names_pure.py;
these tests run the tools as the model calls them (derive and solve ask the server's SymPy).
"""

from __future__ import annotations

from typing import Any

from .test_parameters import _DRAW, _SET, _ParameterTestCase


class TestCanvasNameTools(_ParameterTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.run_single("draw_function", **{**_DRAW, "function_string": "x^2+1", "name": "f"})
        self.run_single("draw_function", **{**_DRAW, "function_string": "sin(x)", "name": "g"})
        self.run_single("create_point", x=2, y=-3, name="A", color=None)

    def _evaluate(self, expression: str, **variables: Any) -> Any:
        return self.run_single("evaluate_expression", expression=expression, variables=variables or None)

    def test_evaluate_expression(self) -> None:
        self.assertEqual(self._evaluate("f(3)"), 10)
        self.assertAlmostEqual(self._evaluate("2f(3) + g(1)"), 20.8414709848079)
        self.assertEqual(self._evaluate("3*A.x + 10"), 16)
        self.assertEqual(self._evaluate("f(A.y) - A.y"), 13)
        self.assertEqual(self._evaluate("f(x)", x=3), 10)
        self.assertEqual(self._evaluate("summation('f(n)', 'n', 0, 3)"), 18)
        self.assertEqual(self._evaluate("5*x - 1", x=2), 9)
        self.assertEqual(self._evaluate("f(2)f(1)"), 10)
        self.assertEqual(self._evaluate("summation('k(k+1)', 'k', 1, 5)"), 70)
        self.assertIn("F is not a plotted function", self._evaluate("F(3)"))
        self.assertIn("no point named B", self._evaluate("B.x"))

    def test_evaluate_expression_with_sliders_and_pieces(self) -> None:
        self.run_single("set_parameter", **{**_SET, "name": "a", "value": 2})
        self.run_single("draw_function", **{**_DRAW, "function_string": "a*|x|", "name": "h", "undefined_at": [1]})
        pieces = [
            {"expression": "x^2", "left": None, "right": 1, "left_inclusive": True, "right_inclusive": False},
            {"expression": "2x+1", "left": 1, "right": None, "left_inclusive": True, "right_inclusive": True},
        ]
        self.run_single("draw_piecewise_function", pieces=pieces, name="p", color=None)
        self.assertEqual(self._evaluate("a*h(-3)"), 12)
        self.assertEqual(self._evaluate("h(-3)", a=5), 15)
        self.assertIn("h is undefined at x = 1", self._evaluate("h(1)"))
        self.assertEqual(self._evaluate("p(0.5) + p(f(1))"), 5.25)
        self.assertIn("p is a piecewise function", self.run_single("derive", expression="p(x)", variable="x"))

    def test_symbolic_tools(self) -> None:
        self.assertEqual(self.run_single("derive", expression="f(x)", variable="x"), "2*x")
        area = self.run_single("integrate", expression="f(x)", variable="x", lower_bound=0, upper_bound=1)
        self.assertEqual(area, "4/3")
        slope = self.run_single("limit", expression="(f(2+h)-f(2))/h", variable="h", value_to_approach="0")
        self.assertEqual(slope, "4")
        self.assertEqual(self.run_single("solve", equation="f(x) = 5", variable="x", interval=None), "[-2,2]")
        steps = self.run_single("check_steps", steps=["f(x)", "x^2 + 1"])
        self.assertEqual(steps["verdict"], "equivalent")
        solved = self.run_single("check_steps", steps=["f(x) = 5", "x^2 = 4", "x = 2"], given=None)
        self.assertEqual((solved["first_wrong_step"], solved["solutions"]), (3, "x = -2 or x = 2"))
        system = self.run_single("solve_system_of_equations", equations=["y = f(x)", "y = 5"])
        self.assertEqual(system, "x1 = -2, y1 = 5, x2 = 2, y2 = 5")

    def test_products_keep_their_meaning(self) -> None:
        self.assertEqual(self.run_single("solve", equation="x(x+1) = 0", variable="x", interval=None), "[-1,0]")
        self.assertEqual(self.run_single("expand", expression="b(c+1)", variable=None), "b*c+b")

    def test_a_function_that_is_not_plotted_is_refused(self) -> None:
        for expression in ("h(x)", "u(x)^2", "f'(x)", "(f+g)(x)"):
            result = self.run_single("derive", expression=expression, variable="x")
            self.assertTrue(result.startswith("Error"), f"{expression}: {result}")

    def test_parameters_stay_letters_unless_the_tool_needs_numbers(self) -> None:
        self.run_single("set_parameter", **{**_SET, "name": "a", "value": 2})
        self.run_single("draw_function", **{**_DRAW, "function_string": "a*x^2", "name": "k"})
        self.assertEqual(self.run_single("derive", expression="k(x)", variable="x"), "2*a*x")
        self.assertEqual(self.run_single("solve", equation="k(2) = 12", variable="a", interval=None), "[3]")
        slope = {"expression": "(k(x+a)-k(x))/a", "variable": "a", "value_to_approach": "0"}
        self.assertIn("a is a parameter inside k", self.run_single("limit", **slope))
        self.run_single("draw_function", **{**_DRAW, "function_string": "1/(x^2-a)", "name": "q"})
        area = {"expression": "q(x)", "variable": "x", "lower_bound": 0}
        self.assertIn("improper", self.run_single("integrate", upper_bound=3, **area))
        self.assertIn("-0.623225", self.run_single("integrate", upper_bound=1, **area))
        line = self.run_single("solve_system_of_equations", equations=["y = f(x)", "y = a*x + 4"])
        self.assertEqual(line, "x1 = -1, y1 = 2, x2 = 3, y2 = 10")
        numeric = {"variable": "x", "lower_bound": 0, "upper_bound": 3, "method": None, "steps": None}
        self.assertAlmostEqual(self.run_single("numeric_integrate", expression="k(x)", **numeric)["value"], 18)
        inequality = self.run_single("solve", equation="k(x) < 8", variable="x", interval=None)
        self.assertTrue(inequality.startswith("-2 < x < 2"), inequality)
