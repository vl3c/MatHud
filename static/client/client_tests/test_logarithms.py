"""log(x) is the logarithm to base 10 everywhere, and older saved drawings keep their shape.

The Python evaluator, math.js (static/mathjs_notation.js) and SymPy read the same text; the
conversion of older states itself is covered by server_tests/test_saved_notation.py.
"""

from __future__ import annotations

import json
import math
import unittest
from typing import Any, Dict

from browser import window

from chat.slash_command_handler import SlashCommandHandler
from expressions.expression_evaluator import ExpressionEvaluator
from expressions.expression_validator import ExpressionValidator
from tools.result_processor import LOG_BASE_NOTE, ResultProcessor
from utils.algebra.linear_algebra_utils import LinearAlgebraUtils
from utils.cas.symbolic_checks import SymbolicChecks
from view.canvas import Canvas
from workspace.saved_notation import CONVERSION_NOTE, NOTATION_KEY
from workspace.workspace_manager import WorkspaceManager

# Each reads the same in Python and math.js, at x = 1000
SPELLINGS: Dict[str, float] = {
    "log(x)": 3.0,
    "log (x)": 3.0,
    "2log(x)": 6.0,
    "log|x|": 3.0,
    "log^2(x)": 9.0,
    "log(x)^2": 9.0,
    "log²(x)": 9.0,
    "log(x, 10)": 3.0,
    "log10(x)": 3.0,
    "log(x)/log(10)": 3.0,
    "ln(x)/ln(10)": 3.0,
    "ln(x)": math.log(1000),
    "log(x, e)": math.log(1000),
    "log2(x)": math.log2(1000),
}


def _item(name: str, **args: Any) -> Dict[str, Any]:
    return {"name": name, "args": args}


# Saved when log(x) was the natural logarithm: no NOTATION_KEY
OLD_STATE: Dict[str, Any] = {
    "Parameters": [_item("b", value=5, min=1, max=10, step=1)],
    "Points": [
        _item("A", position={"x": 0, "y": 0}),
        _item("P", position={"x": math.log(5), "y": 1}, x_expression="log(b)", y_expression="1"),
    ],
    "Circles": [_item("A(log(b))", center="A", radius=math.log(5), radius_expression="log(b)")],
    "Functions": [_item("f", function_string="2log(x) + 1", left_bound=None, right_bound=None)],
    "PiecewiseFunctions": [
        _item(
            "h",
            pieces=[
                {"expression": "log(x)", "left": 0, "right": 5, "left_inclusive": False, "right_inclusive": True},
                {"expression": "x", "left": 5, "right": None, "left_inclusive": False, "right_inclusive": False},
            ],
        )
    ],
    "ParametricFunctions": [_item("c", x_expression="t", y_expression="log(t)", t_min=1, t_max=5)],
    "PolarFunctions": [_item("r", r_expression="log(θ + 2)", theta_min=0, theta_max=6)],
    "ImplicitCurves": [_item("i", equation="log(x) + y = 1", color="red")],
    "InequalityColoredAreas": [_item("n", inequality="y < log(x)", color="red", opacity=0.3)],
}


class TestEveryEvaluatorAgrees(unittest.TestCase):
    def test_python_and_math_js(self) -> None:
        for text, expected in SPELLINGS.items():
            with self.subTest(text=text):
                self.assertAlmostEqual(ExpressionValidator.parse_function_string(text)(1000), expected, places=10)
                in_math_js = ExpressionValidator.parse_function_string(text, use_mathjs=True)
                self.assertAlmostEqual(float(in_math_js(1000)), expected, places=10)

    def test_the_evaluation_tool(self) -> None:
        self.assertAlmostEqual(float(ExpressionEvaluator.evaluate_expression("log(1000)")), 3.0, places=12)
        self.assertAlmostEqual(float(ExpressionEvaluator.evaluate_expression("ln(e^2)")), 2.0, places=12)
        self.assertAlmostEqual(SymbolicChecks.numeric_value("log(100) + ln(e)"), 3.0, places=12)

    def test_linear_algebra(self) -> None:
        result = LinearAlgebraUtils.evaluate_expression([{"name": "s", "value": 100}], "log(s) + ln(e)")
        self.assertAlmostEqual(result["value"], 3.0, places=12)

    def test_math_js_functions_built_on_log_are_unchanged(self) -> None:
        self.assertAlmostEqual(float(window.math.evaluate("log1p(1)")), math.log(2), places=12)
        self.assertAlmostEqual(float(window.math.evaluate("log(-1)").im), math.pi / math.log(10), places=12)


class TestOlderDrawings(unittest.TestCase):
    def setUp(self) -> None:
        self.canvas = Canvas(500, 500, draw_enabled=False)
        self.manager = WorkspaceManager(self.canvas)
        parameters = self.canvas.drawable_manager.parameter_manager
        previous_owner = parameters.claim_namespace()
        self.addCleanup(parameters.release_namespace, previous_owner)

    def _only(self, class_name: str) -> Any:
        drawables = self.canvas.get_drawables_by_class_name(class_name)
        self.assertEqual(len(drawables), 1, class_name)
        return drawables[0]

    def test_every_expression_keeps_its_shape(self) -> None:
        self.assertEqual(self.manager.restore_canvas_state(OLD_STATE), [])
        self._assert_natural()
        # Saved again, the drawing is marked and comes back the same
        saved = json.loads(json.dumps(self.manager.snapshot_canvas_state()))
        self.assertIn(NOTATION_KEY, saved)
        self.assertEqual(self.manager.restore_canvas_state(saved), [])
        self._assert_natural()

    def _assert_natural(self) -> None:
        natural = math.log(4)
        self.assertAlmostEqual(self._only("Function").function(4), 2 * natural + 1, places=10)
        self.assertAlmostEqual(self._only("PiecewiseFunction").function(4), natural, places=10)
        self.assertAlmostEqual(self._only("ParametricFunction").evaluate_y(4), natural, places=10)
        self.assertAlmostEqual(self._only("PolarFunction").radius(2), natural, places=10)
        self.assertEqual(self._only("ImplicitCurve").equation, "ln(x) + y = 1")
        self.assertEqual(self._only("InequalityColoredArea").inequality, "y < ln(x)")
        circle = self._only("Circle")
        self.assertEqual(circle.name, "A(ln(b))")
        self.assertAlmostEqual(circle.radius, math.log(5), places=10)
        self.canvas.drawable_manager.parameter_manager.set_parameter("b", 2)
        self.assertAlmostEqual(self._only("Circle").radius, math.log(2), places=10)
        point = next(one for one in self.canvas.get_drawables_by_class_name("Point") if one.name == "P")
        self.assertAlmostEqual(point.x, math.log(2), places=10)
        self.canvas.drawable_manager.parameter_manager.set_parameter("b", 5)

    def test_a_new_drawing_keeps_base_ten(self) -> None:
        self.canvas.draw_function("log(x)", name="f")
        saved = json.loads(json.dumps(self.manager.snapshot_canvas_state()))
        self.assertEqual(self.manager.restore_canvas_state(saved), [])
        self.assertAlmostEqual(self._only("Function").function(1000), 3.0, places=10)

    def test_export_and_import(self) -> None:
        handler = SlashCommandHandler(self.canvas, self.manager, None)  # type: ignore[arg-type]
        self.canvas.draw_function("log(x)", name="f")
        exported = handler.execute("/export").message
        imported = handler.execute(f"/import {exported}")
        self.assertTrue(imported.success, imported.message)
        self.assertNotIn(CONVERSION_NOTE, imported.message)
        self.assertAlmostEqual(self._only("Function").function(1000), 3.0, places=10)

        imported = handler.execute(f"/import {json.dumps(OLD_STATE)}")
        self.assertTrue(imported.success, imported.message)
        self.assertIn(CONVERSION_NOTE, imported.message)
        self._assert_natural()


class TestResultNote(unittest.TestCase):
    """A result with log(...) in it tells the model which base that is."""

    def _entry(self, name: str, arguments: Dict[str, Any], result: Any, is_error: bool = False) -> Dict[str, Any]:
        traced = {
            "function_name": name,
            "arguments": arguments,
            "result_key": "key",
            "result": result,
            "is_error": is_error,
        }
        entries = ResultProcessor.build_tool_call_results([{"id": "1"}], [traced])  # type: ignore[list-item]
        entry: Dict[str, Any] = entries[0]["result"]
        return entry

    def test_calls_with_a_base_ten_log(self) -> None:
        for name, arguments, result in (
            ("evaluate_expression", {"expression": "log(100)"}, 2),
            ("solve", {"equation": "10^x = 5"}, "[log(5)]"),
            ("draw_piecewise_function", {"pieces": [{"expression": "2log(x)"}]}, "ok"),
        ):
            entry = self._entry(name, arguments, result)
            self.assertEqual(entry, {"key": result, "note": LOG_BASE_NOTE})

    def test_other_calls(self) -> None:
        for name, arguments, result, is_error in (
            ("evaluate_expression", {"expression": "ln(100) + log(8, 2) + log10(5)"}, 8, False),
            ("evaluate_expression", {"expression": "log(100"}, "Error", True),
            ("create_label", {"text": "log(x)"}, "ok", False),
            ("search_tools", {"query": "log(x)"}, "ok", False),
        ):
            self.assertEqual(self._entry(name, arguments, result, is_error), {"key": result})
