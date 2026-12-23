"""Saved states written when log(x) was the natural logarithm keep their drawing (saved_notation.py)."""

from __future__ import annotations

import ast
import glob
import os
import re
import unittest
from copy import deepcopy
from typing import Any, Dict, Set, Tuple

from server_tests import client_renderer  # noqa: F401  (puts static/client on the path, with a browser stub)

from workspace.saved_notation import (
    CONVERSION_NOTE,
    CURRENT_NOTATION,
    EXPRESSION_ARGS,
    NOTATION_KEY,
    conversion_note,
    in_current_notation,
    with_notation,
)

CLIENT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static", "client")

# The methods of a drawable that build its saved state
STATE_METHODS = {"get_state", "_plot_args"}
# Args that may hold an expression, by name, and those among them that hold a drawable's name
EXPRESSION_KEY = re.compile(r"expression|equation|inequality|function|pieces|formula")
NAMES_NOT_EXPRESSIONS = {
    ("ContinuousPlots", "function_name"),
    ("ClosedShapeColoredAreas", "expression"),  # a region such as "ABC & A(5)"; circles in it are renamed
    ("Circles", "circle_formula"),  # numbers
    ("Ellipses", "ellipse_formula"),
}


def _item(name: str, **args: Any) -> Dict[str, Any]:
    return {"name": name, "args": args}


OLD_STATE: Dict[str, Any] = {
    "Points": [
        _item("P", position={"x": 0.69, "y": 1}, x_expression="log(b)", y_expression="b"),
        _item("A", position={"x": 0, "y": 0}),
    ],
    "Circles": [
        _item("A(log(b))", center="A", radius=0.69, radius_expression="log(b)"),
        _item("A(log(b))_2", center="A", radius=0.69, radius_expression="log(b)"),
        _item("A(3)", center="A", radius=3),
    ],
    "CircleArcs": [_item("ArcMaj PQ", circle_name="A(log(b))_2", radius=0.69)],
    "ClosedShapeColoredAreas": [_item("area_1", circle="A(log(b))", expression="A(log(b)) - A(3)")],
    "Functions": [
        _item("f", function_string="2log(x) + log10(x)", left_bound=None, right_bound=5),
        _item("g", function_string="log(x, 2) + ln(x) + ln(log(x), 3)", undefined_at=[0]),
    ],
    "PiecewiseFunctions": [
        _item("h", pieces=[{"expression": "log|x|", "left": None, "right": 1, "left_inclusive": False}]),
    ],
    "ParametricFunctions": [_item("c", x_expression="t", y_expression="log(t)", t_min=1, t_max=5)],
    "PolarFunctions": [_item("r", r_expression="log(θ + 1)", theta_min=0, theta_max=6)],
    "ImplicitCurves": [_item("i", equation="log(x) + y^2 = 1", color="red")],
    "InequalityColoredAreas": [_item("n", inequality="y < log(x)", color="red")],
    "SequencePlots": [_item("s", expression="log(n)", n_from=1)],
    "CobwebPlots": [_item("w", function="log(x) + 2", x0=1)],
    "Labels": [_item("label", text="log(x) and A(log(b))", position={"x": 0, "y": 0})],
    "computations": [{"expression": "log(100)", "result": 4.605170185988092}],
    "coordinate_system": {"mode": "cartesian"},
}


class TestOlderStates(unittest.TestCase):
    def setUp(self) -> None:
        self.converted = in_current_notation(OLD_STATE)

    def _args(self, bucket: str, index: int = 0) -> Dict[str, Any]:
        args: Dict[str, Any] = self.converted[bucket][index]["args"]
        return args

    def test_every_expression_is_written_with_ln(self) -> None:
        self.assertEqual(self._args("Points")["x_expression"], "ln(b)")
        self.assertEqual(self._args("Circles")["radius_expression"], "ln(b)")
        self.assertEqual(self._args("Functions")["function_string"], "2ln(x) + log10(x)")
        self.assertEqual(self._args("Functions", 1)["function_string"], "log(x, 2) + ln(x) + log(ln(x), 3)")
        self.assertEqual(self._args("PiecewiseFunctions")["pieces"][0]["expression"], "ln|x|")
        self.assertEqual(self._args("ParametricFunctions")["y_expression"], "ln(t)")
        self.assertEqual(self._args("PolarFunctions")["r_expression"], "ln(θ + 1)")
        self.assertEqual(self._args("ImplicitCurves")["equation"], "ln(x) + y^2 = 1")
        self.assertEqual(self._args("InequalityColoredAreas")["inequality"], "y < ln(x)")
        self.assertEqual(self._args("SequencePlots")["expression"], "ln(n)")
        self.assertEqual(self._args("CobwebPlots")["function"], "ln(x) + 2")
        self.assertEqual(self.converted["computations"][0]["expression"], "ln(100)")

    def test_circles_named_after_their_radius_keep_their_references(self) -> None:
        self.assertEqual([one["name"] for one in self.converted["Circles"]], ["A(ln(b))", "A(ln(b))_2", "A(3)"])
        self.assertEqual(self._args("CircleArcs")["circle_name"], "A(ln(b))_2")
        self.assertEqual(self._args("ClosedShapeColoredAreas")["circle"], "A(ln(b))")
        self.assertEqual(self._args("ClosedShapeColoredAreas")["expression"], "A(ln(b)) - A(3)")

    def test_the_rest_is_unchanged(self) -> None:
        self.assertEqual(self.converted["Labels"], OLD_STATE["Labels"])
        self.assertEqual(self.converted["coordinate_system"], OLD_STATE["coordinate_system"])
        self.assertEqual(self._args("Functions", 1)["undefined_at"], [0])
        self.assertEqual(set(self.converted), set(OLD_STATE))

    def test_the_state_given_is_not_changed(self) -> None:
        before = deepcopy(OLD_STATE)
        in_current_notation(OLD_STATE)
        self.assertEqual(OLD_STATE, before)

    def test_the_user_is_told(self) -> None:
        self.assertEqual(conversion_note(OLD_STATE), CONVERSION_NOTE)
        self.assertEqual(conversion_note({"Functions": [_item("f", function_string="ln(x) + x")]}), "")

    def test_a_named_circle_is_not_renamed(self) -> None:
        state = {"Circles": [_item("log(b)", center="A", radius=3)]}
        self.assertEqual(in_current_notation(state), state)

    def test_malformed_items_are_left_to_the_restorer(self) -> None:
        state = {"Functions": [None, "x", {"name": "f"}, _item("g", function_string=None)], "Circles": {}, "Points": 3}
        self.assertEqual(in_current_notation(state), state)


class TestCurrentStates(unittest.TestCase):
    def test_a_marked_state_keeps_its_log(self) -> None:
        marked = with_notation(OLD_STATE)
        self.assertEqual(marked[NOTATION_KEY], CURRENT_NOTATION)
        self.assertNotIn(NOTATION_KEY, OLD_STATE)
        self.assertIs(in_current_notation(marked), marked)
        self.assertEqual(conversion_note(marked), "")


class TestExpressionArgs(unittest.TestCase):
    def test_every_expression_a_drawable_saves_is_in_the_table(self) -> None:
        saved = _saved_expression_args() - NAMES_NOT_EXPRESSIONS
        listed = {(bucket, key) for bucket, keys in EXPRESSION_ARGS.items() for key in keys}
        self.assertEqual(sorted(saved), sorted(listed))


def _saved_expression_args() -> Set[Tuple[str, str]]:
    """(bucket, key) for the keys in every drawable's saved state that may hold an expression."""
    found: Set[Tuple[str, str]] = set()
    for path in glob.glob(os.path.join(CLIENT_DIR, "drawables", "*.py")):
        with open(path, encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                methods = {one.name: one for one in node.body if isinstance(one, ast.FunctionDef)}
                bucket = _returned_text(methods["get_class_name"]) + "s" if "get_class_name" in methods else ""
                for method in STATE_METHODS & set(methods):
                    found |= {(bucket, key) for key in _keys(methods[method]) if EXPRESSION_KEY.search(key)}
    return found


def _returned_text(method: ast.FunctionDef) -> str:
    """The text a method returns, or "" (a base class whose subclasses decide)."""
    returned = [node.value for node in ast.walk(method) if isinstance(node, ast.Return)]
    return next((str(value.value) for value in returned if isinstance(value, ast.Constant)), "")


def _keys(method: ast.FunctionDef) -> Set[str]:
    """The text keys of the dicts a method builds or assigns into."""
    keys: Set[str] = set()
    for node in ast.walk(method):
        parts = node.keys if isinstance(node, ast.Dict) else [node.slice] if isinstance(node, ast.Subscript) else []
        keys |= {part.value for part in parts if isinstance(part, ast.Constant) and isinstance(part.value, str)}
    return keys


if __name__ == "__main__":
    unittest.main()
