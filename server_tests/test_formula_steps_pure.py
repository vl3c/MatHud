"""Tests for check_steps on rearranged formulas (utils.cas.formula_checker) in CPython.

relation_steps_harness stands in for math.js; client_tests/test_relation_steps.py runs some of
these in the browser.
"""

from __future__ import annotations

import unittest
from typing import Any, Dict, List, Optional, Tuple

from server_tests.relation_steps_harness import check

Steps = List[str]
Given = Optional[List[str]]

RIGHT: List[Tuple[Steps, Given]] = [
    (["v = u + a*t", "v - u = a*t", "t = (v - u)/a"], None),
    (["A = b*h/2", "h = 2A/b"], None),
    (["1/f = 1/u + 1/v", "1/v = 1/f - 1/u", "v = f*u/(u - f)"], None),
    (["P*V = n*R*T", "T = P*V/(n*R)"], None),
    (["V = 4/3*pi*r^3", "r = cbrt(3*V/(4*pi))"], None),
    (["y = e^(k*x)", "ln(y) = k*x", "x = ln(y)/k"], None),
    (["a*x^2 + b*x + c = 0", "x = (-b ± sqrt(b^2 - 4*a*c))/(2*a)"], None),
    (["y = x^2 - 4x + 3", "y = (x-2)^2 - 1", "y = (x-1)*(x-3)"], None),
    (["x^2 + y^2 - 4x = 0", "(x-2)^2 + y^2 = 4"], None),
    (["x*y = 0", "x = 0 or y = 0"], None),
    (["F = 9/5*C + 32", "C = 5/9*(F - 32)", "C = 0.556*(F - 32)"], None),
    # right for a length, a time or a speed
    (["A = pi*r^2", "r^2 = A/pi", "r = sqrt(A/pi)"], ["r > 0"]),
    (["T = 2*pi*sqrt(L/g)", "T^2 = 4*pi^2*L/g", "g = 4*pi^2*L/T^2"], ["T > 0"]),
    (["m*g*h = m*v^2/2", "v = sqrt(2*g*h)"], ["v > 0", "m > 0"]),
    (["a*x > b", "x > b/a"], ["a > 0"]),
    (["a*x > b", "x < b/a"], ["a < 0"]),
    (["3x - 4y < 8", "-4y < 8 - 3x", "y > -2 + 3x/4"], None),
    # values put in at the end
    (["v = u + a*t", "v = 2 + 3*4", "v = 14"], ["u = 2", "a = 3", "t = 4"]),
]

# With the number of the first wrong step and its verdict
WRONG: List[Tuple[Steps, Given, int, str]] = [
    (["v = u + a*t", "v - u = a*t", "t = v - u/a"], None, 3, "not_equivalent"),
    (["1/f = 1/u + 1/v", "f = u + v"], None, 2, "not_equivalent"),
    (["a*x + b = c", "x + b = c/a", "x = c/a - b"], None, 2, "not_equivalent"),
    (["v^2 = u^2 + 2*a*s", "v = u + sqrt(2*a*s)"], None, 2, "not_equivalent"),
    (["F = G*m*M/r^2", "r = G*m*M/F"], ["r > 0"], 2, "not_equivalent"),
    (["S = a/(1-r)", "r = a/S - 1"], None, 2, "not_equivalent"),
    (["N = M*e^(-k*t)", "ln(N/M) = -k*t", "k = ln(N/M)/t"], ["N > 0", "M > 0"], 3, "not_equivalent"),
    (["y = x^2 - 4x + 3", "y = (x-2)^2 + 1"], None, 2, "not_equivalent"),
    (["a*x > b", "x < b/a"], ["a > 0"], 2, "not_equivalent"),
    # dividing by the unknown, and by one of two unknowns
    (["a*x^2 = b*x", "a*x = b", "x = b/a"], None, 2, "loses_solutions"),
    (["x*y = 2*y", "x = 2"], None, 2, "loses_solutions"),
    (["(x-1)*(y-5) = 0", "x = 1"], None, 2, "loses_solutions"),
]

UNDECIDED: List[Tuple[Steps, Given, str]] = [
    (["A = pi*r^2", "r = sqrt(A/pi)"], None, "pass ['r > 0'] in given"),
    (["a*x > b", "x > b/a"], None, "pass ['a > 0'] in given"),
    (["a*x > b", "x < b/a"], None, "pass the signs of the letters in given"),
    (["v = u + a*t", "v = 2 + 3*4", "v = 14"], None, "pass what was put in"),
    (["y = m*x + b", "x = (y - q)/m"], None, "q is not in the steps before"),
    (["x + y = 5", "x - y = 1", "2x = 6", "x = 3"], None, "another equation of a system"),
    (["y = mx + b", "x = (y - b)/m"], None, "write m*x"),
]


def _judged(steps: Steps, given: Given) -> Dict[str, Any]:
    result = check(steps, given)
    if not isinstance(result, dict):
        raise AssertionError(f"{steps}: {result}")
    return result


class TestFormulaSteps(unittest.TestCase):
    def test_right_derivations(self) -> None:
        for steps, given in RIGHT:
            with self.subTest(steps=steps):
                result = _judged(steps, given)
                self.assertEqual(result["verdict"], "equivalent", result["summary"])

    def test_wrong_derivations(self) -> None:
        for steps, given, number, verdict in WRONG:
            with self.subTest(steps=steps):
                result = _judged(steps, given)
                self.assertEqual(result["first_wrong_step"], number, result["summary"])
                self.assertEqual(result["steps"][number - 2]["verdict"], verdict)

    def test_what_needs_given_is_undecided(self) -> None:
        for steps, given, reason in UNDECIDED:
            with self.subTest(steps=steps):
                result = _judged(steps, given)
                self.assertEqual(result["verdict"], "undecided", result["summary"])
                self.assertIn(reason, result["summary"])

    def test_a_reason_names_the_sample_values(self) -> None:
        reason = _judged(["v = u + a*t", "t = v - u/a"], None)["steps"][0]["reason"]
        self.assertEqual(
            reason,
            "with a = 2, u = 3, v = 5: t = 1 solves step 1 but not step 2; t = 7/2 solves step 2 but not step 1 (there u + a*t = 10)",
        )

    def test_notes_say_what_is_assumed(self) -> None:
        for steps, given, note in (
            (["Q = m*c*(T2 - T1)", "T2 = Q/(m*c) + T1"], None, "Assumes m != 0 and c != 0."),
            (["a*x = a*y", "x = y"], None, "Assumes a != 0."),
            (["a*x - c*x = d", "x = d/(a - c)"], None, "Assumes a - c != 0."),
        ):
            with self.subTest(steps=steps):
                self.assertIn(note, _judged(steps, given)["notes"])
        for condition in ("a > 0", "a != 0"):
            self.assertEqual(
                _judged(["v = u + a*t", "t = (v - u)/a"], [condition])["notes"],
                ["Checked for t, with sample values for a, u and v."],
            )

    def test_a_glued_product_with_a_given_value_is_refused(self) -> None:
        self.assertIn(
            "write the product as a*x", str(check(["ax + b = c", "x = (c-b)/a"], ["a = 2", "b = 1", "c = 7"]))
        )


if __name__ == "__main__":
    unittest.main()
