"""math.js reads numbers, names, operators and calls from text, and nothing that reaches into objects.

static/mathjs_guard.js wraps the math.js functions that take text, so these tests use the instance on the page.
"""

from __future__ import annotations

import json
import unittest
from typing import Any, List

from browser import window

from expressions.unit_conversion import convert
from numeric_solver import solve_numeric
from utils.algebra.linear_algebra_utils import LinearAlgebraUtils
from utils.calculus.integrals import numeric_integrate

PROPERTY = "size([1,2]).toArray().length"

REFUSED = [
    PROPERTY,
    "[1,2].length",
    '[1,2]["length"]',
    "[1,2].map(sqrt)",
    "[1,2][typeOf(1)]",
    "a = 1",
    "f(x) = x",
    "1; 2",
    "1\n2",
    "{a: 1}",
    'evaluate("1 + 1")',
    "map([1], evaluate)",
    'import("x")',
    "createUnit(1)",
    "compile(1)",
    "subset([1,2], index(1))",
    '"text"',
    "numeric(1, 2)",
]

ALLOWED = [
    ("2 + 3*4^2", 50),
    ("sqrt(16) + max(1, 2, 3)", 7),
    ("x^2 + 1", 10),
    ("x > 2 ? 1 : 0", 1),
    ("[1, 2; 3, 4][2, 1]", 3),
    ("det([1, 2; 3, 4])", -2),
    ("sum(map([1, 4], sqrt))", 3),
    ("5!", 120),
    ('norm([3, 4; 0, 0], "fro")', 5),
    ("sum(1:4)", 10),
    ("[1, 2; 3, 4][size([1, 2; 3, 4])[1], 1]", 3),
    ('sort([1, 3, 2], "desc")[1]', 3),
]


class TestMathjsGuard(unittest.TestCase):
    def _assert_refused(self, action: Any, text: str) -> None:
        try:
            result = action(text)
        except Exception as error:
            self.assertIn("is not allowed in an expression", str(error), text)
            return
        self.fail(f"{text!r} was accepted and gave {result}")

    def test_every_way_to_read_text_refuses(self) -> None:
        math = window.math
        for read in (math.parse, math.compile, math.evaluate, lambda text: math.evaluate(text, {"x": 1})):
            for text in REFUSED:
                with self.subTest(text=text):
                    self._assert_refused(read, text)
        self._assert_refused(lambda text: math.rationalize(text, {}, True), PROPERTY)

    def test_the_message_says_what_is_not_allowed(self) -> None:
        # Not assertRaises: Brython 3.15 hands a JavaScript error to a `with` block unconverted
        try:
            window.math.evaluate("a = 1")
        except Exception as error:
            self.assertIn("An assignment (=) is not allowed in an expression", str(error))
            return
        self.fail("an assignment was accepted")

    def test_mathematics_still_works(self) -> None:
        for text, expected in ALLOWED:
            with self.subTest(text=text):
                self.assertAlmostEqual(float(window.math.evaluate(text, {"x": 3})), expected)
                self.assertAlmostEqual(float(window.math.compile(text).evaluate({"x": 3})), expected)

    def test_index_can_be_a_variable(self) -> None:
        self.assertEqual(window.math.evaluate("index + 1", {"index": 2}), 3)
        self.assertEqual(window.math.compile("index + 1").evaluate({"index": 2}), 3)

    def test_every_other_name_can_be_an_object_of_the_caller(self) -> None:
        self.assertEqual(window.math.evaluate("help + 1", {"help": 2}), 3)

    def test_the_tools_refuse(self) -> None:
        def linear_algebra(text: str) -> Any:
            # An object named like the method gets the name past the tool's own list of names
            objects: List[Any] = [{"name": "A", "value": [[1, 2], [3, 4]]}, {"name": "map", "value": 1}]
            return LinearAlgebraUtils.evaluate_expression(objects, text)

        self.assertIn("Calling a method is not allowed", str(linear_algebra("A.map(sqrt)")))
        self._assert_refused(lambda text: numeric_integrate(text, "x", 0, 1), f"x + {PROPERTY}")
        self.assertIn("is not allowed in an expression", str(convert(1, f"m; {PROPERTY}; m", "cm")))

    def test_solve_numeric_finds_nothing_in_refused_text(self) -> None:
        self.assertEqual(json.loads(solve_numeric([f"x = {PROPERTY}"]))["solutions"], [])  # its value is 1

    def test_the_unit_chain_converts(self) -> None:
        self.assertIn("20.1168", convert(1, "chain", "m"))
