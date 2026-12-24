"""math.js reads numbers, names, operators and calls from text, and nothing that reaches into objects.

static/mathjs_guard.js wraps the math.js functions that take text, so these tests use the instance on the page.
"""

from __future__ import annotations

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
    "version",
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
]


class TestMathjsGuard(unittest.TestCase):
    def _assert_refused(self, action: Any, text: str) -> None:
        try:
            result = action(text)
        except Exception as error:
            self.assertNotIn("is not a function", str(error))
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
        with self.assertRaises(Exception) as caught:
            window.math.evaluate("a = 1")
        self.assertIn("An assignment (=) is not allowed in an expression", str(caught.exception))

    def test_mathematics_still_works(self) -> None:
        for text, expected in ALLOWED:
            with self.subTest(text=text):
                self.assertAlmostEqual(float(window.math.evaluate(text, {"x": 3})), expected)
                self.assertAlmostEqual(float(window.math.compile(text).evaluate({"x": 3})), expected)

    def test_a_name_the_caller_gives_hides_the_function(self) -> None:
        self.assertEqual(window.math.evaluate("index + 1", {"index": 2}), 3)

    def test_the_tools_refuse(self) -> None:
        def linear_algebra(text: str) -> Any:
            objects: List[Any] = [{"name": "A", "value": [[1, 2], [3, 4]]}]
            return LinearAlgebraUtils.evaluate_expression(objects, text)

        self._assert_refused(linear_algebra, "A.length")
        self._assert_refused(linear_algebra, "size(A).toArray()")
        self._assert_refused(lambda text: numeric_integrate(text, "x", 0, 1), f"x + {PROPERTY}")

    def test_a_property_name_cannot_be_smuggled_in_as_an_object_name(self) -> None:
        for name in ("A.map", "constructor()", "__proto__", "1A", "A B"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                LinearAlgebraUtils.evaluate_expression([{"name": name, "value": 1}], "1 + 1")

    def test_solve_numeric_and_convert_never_run_it(self) -> None:
        self.assertNotIn('"x": 2', solve_numeric([f"x = {PROPERTY}"]))
        self.assertIn("Error", str(self._result_or_error(lambda: convert(1, f"m; {PROPERTY}; m", "cm"))))

    def _result_or_error(self, action: Any) -> Any:
        try:
            return action()
        except Exception as error:
            return f"Error: {error}"
