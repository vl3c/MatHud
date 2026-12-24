"""Pure Python tests for names of drawings in expressions: expressions/canvas_names.py and
canvas_name_tools.py. The Brython suite (client_tests/test_canvas_name_tools.py) runs the
real tools on a real canvas.
"""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence

from server_tests import client_renderer  # noqa: F401  (browser stub, so math.js modules import)
import expressions.compiled_expression as ce
from tools.canvas_name_tools import evaluate_with_canvas_names, reading_canvas_names
from expressions.canvas_names import CanvasNames, PlottedFunction, plotted_function


def _piece(x: float) -> float:
    return x * x if x < 1 else (math.nan if x > 10 else 2 * x + 1)


def _names() -> CanvasNames:
    return CanvasNames(
        {
            "f": plotted_function("x^2+1", lambda x: x * x + 1),
            "g": plotted_function("sin(x)", math.sin),
            "g1": plotted_function("|x|+a", abs),
            "P": plotted_function("15*x-100", lambda x: 15 * x - 100),
            "n": plotted_function("x", lambda x: x),
            "hole": plotted_function("(x^2-1)/(x-1)", lambda x: x + 1, (1.0,)),
            "p": PlottedFunction(None, _piece),
            "sin": plotted_function("2*sin(x)", lambda x: 2 * math.sin(x)),
            "ln": plotted_function("log(x)", math.log),
            "exp": plotted_function("e^x", math.exp),
            "sum": plotted_function("x+3", lambda x: x + 3),
            "tangent": plotted_function("2*x-1", lambda x: 2 * x - 1),
            "f'": plotted_function("2*x", lambda x: 2 * x),
        },
        {"A": ("2.0", "-3.0"), "A'": ("a", "a^2"), "P1": ("0.0", "0.0")},
    )


class _CleanNamespace(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = ce.parameter_values()
        ce.set_parameter_values({"a": 2.0})

    def tearDown(self) -> None:
        ce.set_parameter_values(self._saved)

    def _read(self, text: str, letters: Sequence[str] = ("x",), values: Optional[Mapping[str, Any]] = None) -> str:
        return _names().resolve([text], letters, values, numeric=values is not None)[0]

    def _refused(self, text: str, hint: str, letters: Sequence[str] = ("x",), numeric: bool = False) -> None:
        with self.assertRaises(ValueError) as caught:
            _names().resolve([text], letters, {}, numeric)
        self.assertIn(hint, str(caught.exception))


class TestReadNames(_CleanNamespace):
    def test_function_calls_become_the_expression(self) -> None:
        for text, expected in (
            ("f(x)", "((x)^2+1)"),
            ("f (x)", "((x)^2+1)"),
            ("f(2+h)", "((2+h)^2+1)"),
            ("2f(3)^2", "2((3)^2+1)^2"),
            ("f(g(x))", "(((sin((x))))^2+1)"),
            ("f((x+1)*2) - g(x)", "(((x+1)*2)^2+1) - (sin((x)))"),
            ("g1(x)", "(abs((x))+a)"),
            ("|f(x)| = 5", "|((x)^2+1)| = 5"),
            ("sin(f(x))", "sin(((x)^2+1))"),
            ("f(b+c)", "((b+c)^2+1)"),
            ("(g(b+h)-g(b))/h", "((sin((b+h)))-(sin((b))))/h"),
            ("f'(3)", "(2*(3))"),
            ("πf(x)^2", "π*((x)^2+1)^2"),
            ("tangent(x) = 5", "(2*(x)-1) = 5"),
            ("P(x^2)", "(15*(x^2)-100)"),
            ("P(A.x)", "(15*((2.0))-100)"),
            ("g1(-a/2)", "(abs((-a/2))+a)"),
        ):
            with self.subTest(text=text):
                self.assertEqual(self._read(text), expected)

    def test_point_coordinates(self) -> None:
        self.assertEqual(self._read("3*A.x + A.y"), "3*(2.0) + (-3.0)")
        self.assertEqual(self._read("2A.x"), "2(2.0)")
        self.assertEqual(self._read("A'.y"), "(a^2)")
        self.assertEqual(self._read("f(P1.x)"), "(((0.0))^2+1)")

    def test_products_and_other_texts_are_left_alone(self) -> None:
        for text in (
            "x(x+2)",
            "a(x+1)",
            "a(x)",
            "b(b+1)",
            "2k(m+n)/3",
            "sin(x) + ln(2)",
            "arctan(x)",
            "m(1) + b",
            "A = h(b+c)/2",
            "F = G(m1*m2)/r^2",
            "E = m*h(k2-k1)",
            "F(1+d)",
            "f = 1/T",
            "g = v^2/r",
            "f*T = 1",
            "y = 2x + 1",
            "P = 2x + 2y",
            "n^2 - 1",
            "summation(n^2, n, 1, k)",
            "summation(n(n+1), n, 1, 5)",
            "summation('n(n+1)', 'n', 1, 5)",
            "C(5, 2)",
            "sum(1, 2, 3)",
            "ln(2) + exp(-x)",
            "e(x)",
            "1.5e3*x",
            "summation('n^2', 'n', 0, 5)",
            "5*x - 1",
            "",
        ):
            with self.subTest(text=text):
                self.assertEqual(self._read(text), text)

    def test_letters_named_like_a_function(self) -> None:
        # h is the step of a difference quotient, and g is solved for
        self.assertEqual(self._read("h(2x+h)/h"), "h(2x+h)/h")
        self.assertEqual(self._read("h(2x)/2", ("h",)), "h(2x)/2")
        self.assertEqual(self._read("g*t^2/2 = 5", ("t",)), "g*t^2/2 = 5")
        self.assertEqual(self._read("g = 9.8", ("g",)), "g = 9.8")
        self.assertEqual(_names().resolve(["g = 20x", "P = g - 5x", "P = 0"])[0], "g = 20x")
        self.assertEqual(_names().resolve(["g = 20x", "P = 5x", "g = P"]), ["g = 20x", "P = 5x", "g = P"])
        self.assertEqual(_names().resolve(["g = 9.8", "d = g*t^2/2"]), ["g = 9.8", "d = g*t^2/2"])

    def test_unclear_names_are_refused_with_a_hint(self) -> None:
        for text, hint in (
            ("h(x)", "h is not a plotted function (plotted: P, f, f', g, g1, hole, n, p, tangent)"),
            ("F(2)", "F is not a plotted function"),
            ("f2(x+1)", "write f2*(x+1) for a product"),
            ("(h(b+k)-h(b))/k", "h is not a plotted function"),
            ("h(2x)", "h is not a plotted function"),
            ("G(3)", "G is not a plotted function"),
            ("g1(x+a)", "a is a parameter inside g1 and also a letter of g1(x+a). Use another letter"),
            ("f*g", "f is a plotted function"),
            ("y = f", "f is a plotted function"),
            ("A = P(1+r)^t", "Write P*(1+r) for the product"),
            ("W = m*g(h2-h1)", "g(h2-h1) can be the plotted function g or a product"),
            ("sin(f)", "f is a plotted function"),
            ("f(g)", "g is a plotted function"),
            ("f = 2x + 1", "f is a plotted function"),
            ("u(x)*v(x)", "Plot it first (draw_function with name 'u')"),
            ("g'(x) = 0", "Call derive with expression 'g(x)'"),
            ("sum(3)", "sum is a plotted function, but sum(...) is also a built-in"),
            ("y''(x)", "Call derive"),
            ("f^2(x)", "Write f(x)^2"),
            ("f⁻¹(x)", "solve f(x) = y for x"),
            ("(f+g)(x)", "f(x) + g(x)"),
            ("2*(f∘g)(x)", "f(g(x))"),
            ("f", "write it with its argument, f(x)"),
            ("f = g", "write it with its argument"),
            ("g(2x+g)/g", "g is a plotted function and also a letter here"),
            ("f()", "takes one argument"),
            ("f(1, 2)", "takes one argument"),
            ("f(x", "is not closed"),
            ("hole(1)", "hole is undefined at x = 1"),
            ("p(x)", "p is a piecewise function"),
            ("B.x", "there is no point named B (points on the canvas: A, A', P1)"),
        ):
            with self.subTest(text=text):
                self._refused(text, hint)
        self._refused("f(x+1)", "also a letter here", ("f",))
        self._refused("v(t)", "v is not a plotted function", ("t",))

    def test_the_texts_of_one_call_share_their_letters(self) -> None:
        self.assertEqual(_names().resolve(["h(b+c) = 6", "h = 2"]), ["h(b+c) = 6", "h = 2"])

    def test_values(self) -> None:
        self.assertEqual(self._read("p(0.5) + p(1)", (), {}), "(0.25) + (3.0)")
        self.assertEqual(self._read("p(x)", ("x",), {"x": 3}), "(7.0)")
        self.assertEqual(self._read("p(f(a))", (), {}), "(11.0)")
        self.assertEqual(self._read("f(1)g(2)", (), {}), "((1)^2+1)*(sin((2)))")
        for text in ("summation('k(k+1)', 'k', 1, 5)", "product('2x(x-1)', 'x', 1, 3)"):
            self.assertEqual(self._read(text, (), {}), text)
        self._refused("f(A)", "write f(A.x)", (), numeric=True)
        self._refused("p(x)", "needs a number, as in p(2)", (), numeric=True)
        self._refused("p(11)", "p is undefined at x = 11", (), numeric=True)
        self._refused("q(3)", "q is not a plotted function", (), numeric=True)


class _Drawing(SimpleNamespace):
    """A drawable with the attributes canvas_names reads."""


class _FakeCanvas:
    def __init__(self) -> None:
        self.drawables: Dict[str, List[Any]] = {
            "Function": [
                _Drawing(name="f", function_string="a*x^2", function=lambda x: 2 * x * x, undefined_at=[]),
            ],
            "PiecewiseFunction": [_Drawing(name="p", function=_piece)],
            "Point": [_Drawing(name="A", x=1e-7, y=4.0, x_expression=None, y_expression="a^2")],
        }

    def get_drawables_by_class_name(self, name: str) -> List[Any]:
        return self.drawables.get(name, [])


class TestCanvasNameTools(_CleanNamespace):
    def setUp(self) -> None:
        super().setUp()
        self.calls: List[Dict[str, Any]] = []
        self.canvas: Any = _FakeCanvas()

    def _tool(self, *results: Any) -> Any:
        queue = list(results)

        def tool(**kwargs: Any) -> Any:
            self.calls.append(kwargs)
            return queue.pop(0) if queue else "ok"

        return tool

    def test_symbolic_tools_keep_parameters_as_letters(self) -> None:
        derive = reading_canvas_names(self.canvas, "derive", self._tool())
        self.assertEqual(derive(expression="f(x) + A.y*x", variable="x"), "ok")
        self.assertEqual(derive("f(t)", "t"), "ok")
        self.assertEqual(
            self.calls,
            [
                {"expression": "(a*(x)^2) + (a^2)*x", "variable": "x"},
                {"expression": "(a*(t)^2)", "variable": "t"},
            ],
        )

    def test_tools_that_need_numbers_get_the_values(self) -> None:
        reading_canvas_names(self.canvas, "solve_system_of_equations", self._tool())(equations=["y = f(x)", "y = 5"])
        self.assertEqual(self.calls, [{"equations": ["y = ((2.0)*(x)^2)", "y = 5"]}])

    def test_a_letter_means_one_thing_in_a_call(self) -> None:
        system = reading_canvas_names(self.canvas, "solve_system_of_equations", self._tool())
        system(equations=["y = f(x)", "y = a*x + 4"])
        self.assertEqual(self.calls, [{"equations": ["y = ((2.0)*(x)^2)", "y = (2.0)*x + 4"]}])
        self.calls.clear()
        system(equations=["y = x^2", "y = a*x"])  # no drawing named: as given
        self.assertEqual(self.calls, [{"equations": ["y = x^2", "y = a*x"]}])
        integrate = reading_canvas_names(self.canvas, "integrate", self._tool("Error: first", "[1]"))
        self.assertEqual(integrate(expression="f(2)", variable="a"), "Error: first")  # a stays a letter

    def test_a_slider_is_an_unknown_where_a_system_has_equations_enough(self) -> None:
        solve = reading_canvas_names(self.canvas, "solve_system_of_equations", self._tool())
        for equations, sent in (
            (["f(1) = 3"], ["(a*(1)^2) = 3"]),
            (["f(2) = 8", "b = a + 1"], ["(a*(2)^2) = 8", "b = a + 1"]),
            (["y = f(x)", "a = 2", "y = 8"], ["y = (a*(x)^2)", "a = 2", "y = 8"]),
            (["y = f(x)", "y = a"], ["y = ((2.0)*(x)^2)", "y = (2.0)"]),
        ):
            with self.subTest(equations=equations):
                self.calls.clear()
                solve(equations=equations)
                self.assertEqual(self.calls, [{"equations": sent}])

    def test_a_system_without_a_solution_is_asked_again_when_all_sliders_can_be_unknowns(self) -> None:
        self.canvas.drawables["Function"][0].function_string = "a*x+b"
        ce.set_parameter_values({"a": 2.0, "b": 1.0})
        solve = reading_canvas_names(self.canvas, "solve_system_of_equations", self._tool("No solution: x", "a = 3"))
        self.assertEqual(solve(equations=["f(1) = 5", "a = 3"]), "a = 3")
        self.assertEqual(self.calls[1], {"equations": ["(a*(1)+b) = 5", "a = 3"]})
        self.calls.clear()  # x, y, a and b cannot follow from two equations
        solve = reading_canvas_names(self.canvas, "solve_system_of_equations", self._tool("No real solution.", "?"))
        self.assertEqual(
            solve(equations=["y = f(x)", "x^2 + y^2 = 0"]),
            "No real solution. This is with the parameters at their current values: a = 2, b = 1.",
        )
        self.assertEqual(len(self.calls), 1)

    def test_tools_that_depend_on_the_values_get_them(self) -> None:
        for tool, extra in (("integrate", {}), ("limit", {"value_to_approach": "a"}), ("solve", {"interval": None})):
            with self.subTest(tool=tool):
                self.calls.clear()
                key = "equation" if tool == "solve" else "expression"
                result = reading_canvas_names(self.canvas, tool, self._tool("Error: improper"))(
                    **{key: "f(x) - a*x", "variable": "x", **extra}
                )
                self.assertEqual(result, "Error: improper")
                self.assertEqual([call[key] for call in self.calls], ["((2.0)*(x)^2) - (2.0)*x"])

    def test_a_symbolic_tool_without_an_answer_is_asked_again_with_values(self) -> None:
        simplify = reading_canvas_names(self.canvas, "simplify", self._tool("Error: no", "4"))
        self.assertEqual(simplify(expression="f(x)"), "4")
        self.assertEqual([call["expression"] for call in self.calls], ["(a*(x)^2)", "((2.0)*(x)^2)"])

    def test_the_first_error_stands_when_values_do_not_help(self) -> None:
        factor = reading_canvas_names(self.canvas, "factor", self._tool("Error: first", "Error: second"))
        self.assertEqual(factor(expression="f(x)"), "Error: first")
        self.calls.clear()
        plain = reading_canvas_names(self.canvas, "solve", self._tool("Error: first", "[1]"))
        self.assertEqual(plain(equation="a*x = cos(x)", variable="x"), "Error: first")  # no drawing named
        self.assertEqual(len(self.calls), 1)

    def test_arguments_that_are_not_text_reach_the_tool(self) -> None:
        reading_canvas_names(self.canvas, "check_steps", self._tool())(steps=["f(1)", 3])
        reading_canvas_names(self.canvas, "simplify", self._tool())(expression=None)
        self.assertEqual(self.calls, [{"steps": ["(a*(1)^2)", 3]}, {"expression": None}])

    def test_steps_that_are_equations(self) -> None:
        steps = ["f(x) = 0", "x = 1 or x = ±2", "x ≈ 1.41", "no solution", "x > 0 and x < 5"]
        reading_canvas_names(self.canvas, "check_steps", self._tool())(steps=steps, given=["x > A.x"])
        self.assertEqual(self.calls[0]["steps"][1:], steps[1:])
        self.assertNotIn("f(", self.calls[0]["steps"][0])
        self.assertNotIn("A", self.calls[0]["given"][0])

    def test_evaluate(self) -> None:
        seen: List[Any] = []
        evaluate = evaluate_with_canvas_names(self.canvas, lambda text, variables: seen.append((text, variables)))
        evaluate("f(3) + A.x", None)
        evaluate("p(x)", {"x": 3})
        evaluate("f(3)", {"a": 10})  # the given a wins over the slider
        evaluate(5)
        self.assertEqual(
            seen,
            [("((2.0)*(3)^2) + (0.0000001)", None), ("(7.0)", {"x": 3}), ("(a*(3)^2)", {"a": 10}), (5, None)],
        )


if __name__ == "__main__":
    unittest.main()
