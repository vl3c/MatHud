"""Tests for check_steps on equations and inequalities (utils.cas.relation_checker in Brython).

server_tests/test_relation_steps_pure.py covers the verdicts with stand-ins for math.js; these
pin what math.js and Brython decide: how a step is read, and the solution sets of each kind of
function.
"""

from __future__ import annotations

import json
import unittest
from typing import Any, Dict, List, Optional

from utils.cas.step_checker import StepChecker


def _check(steps: List[str], given: Optional[List[str]] = None) -> Dict[str, Any]:
    result = StepChecker.check_steps(steps, given)
    if not isinstance(result, dict):
        raise AssertionError(f"not a result: {result}")
    return result


class TestRelationSteps(unittest.TestCase):
    def test_right_derivations(self) -> None:
        for steps, given in (
            (["x^2 - 5x + 6 = 0", "(x-2)(x-3) = 0", "x = 2 or x = 3"], None),
            (["x^2 - 2x - 1 = 0", "x = 1 ± sqrt(2)", "x ≈ 2.41 or x ≈ -0.41"], None),
            (["sqrt(x+2) = x", "x + 2 = x^2", "x = 2 or x = -1", "x = 2"], None),
            (["x/(x-1) = 1/(x-1)", "x = 1", "no solution"], None),
            (["ln(A) = 20", "A = e^20"], None),
            (["e^(2x) - 4e^x + 4 = 0", "(e^x - 2)^2 = 0", "x = ln(2)"], None),
            (["|2x + 1| < 7", "-7 < 2x+1 < 7", "-4 < x < 3"], None),
            (["sin(x) = 1/2", "x = π/6 or x = 5π/6"], ["0 <= x <= 2π"]),
            (["sin(x) = 1/2", "x = 30°"], ["0 < x < π/2"]),
            (["6.63e-34*f = 3.315e-19", "f = 3.315e-19/6.63e-34"], None),
            (["A = b*h/2", "A = 6*4/2", "A = 12"], ["b = 6", "h = 4"]),
            (["|x - 3| = x - 3", "x >= 3"], None),
            (["ln(x^2) = 2ln(x)", "x > 0"], None),
            (["(x^2-1)/(x-1) = x + 1", "x != 1"], None),
            (["1/f = 1/10 + 1/15", "1/f = 0.167", "f = 6"], None),
            (["cos(x) = x", "x = 0.739085"], None),
            (["c = 299792458", "c = 3*10^8"], None),
            (["tan(A) = 3/4", "A = 36.87°"], ["0 < A < 90°"]),
            (["R = 1000/7 + 1000/3", "R = 143 + 333", "R = 476"], None),
            (["2 = 2*pi*sqrt(L/9.81)", "0.318 = sqrt(L/9.81)", "0.101 = L/9.81", "L = 0.992"], None),
        ):
            result = _check(steps, given)
            self.assertEqual(result["verdict"], "equivalent", f"{steps}: {result['summary']}")

    def test_wrong_derivations(self) -> None:
        for steps, given, number, verdict in (
            (["2x + 1 = 5", "2x = 6", "x = 3"], None, 2, "not_equivalent"),
            (["x^2 = 4x", "x = 4"], None, 2, "loses_solutions"),
            (["sqrt(x) = -3", "x = 9"], None, 2, "gains_solutions"),
            (["-2x > 6", "x > -3"], None, 2, "not_equivalent"),
            (["sin(x)cos(x) = cos(x)", "sin(x) = 1"], ["0 <= x <= 2π"], 2, "loses_solutions"),
            (["2^x = 5", "x = ln(2)/ln(5)"], None, 2, "not_equivalent"),
            (["3x > 10", "x > 3.33", "x > 100"], None, 3, "loses_solutions"),
            (["x + 1.5 = 3.2", "x + 2.5 = 4.3"], None, 2, "not_equivalent"),
            (["tan(A) = 3/4", "A = 36.78°"], ["0 < A < 90°"], 2, "not_equivalent"),
            (["1/f = 1/20 + 1/30", "1/f = 0.05 + 0.037"], None, 2, "not_equivalent"),
            (["x^2 - 6x + 4 = 0", "x = 3 ± sqrt(5)", "x ≈ 3 ± 2.42"], None, 3, "not_equivalent"),
        ):
            result = _check(steps, given)
            self.assertEqual(result["first_wrong_step"], number, f"{steps}: {result['summary']}")
            self.assertEqual(result["steps"][number - 2]["verdict"], verdict)

    def test_what_mathjs_reads_otherwise(self) -> None:
        for steps, reason in (
            (["log(x) = 2", "x = 100"], "write log10(...)"),
            (["x^3 = -8", "x = (-8)^(1/3)"], "write cbrt(...)"),
            (["x^(2/3) = 4", "x = ±8"], "write cbrt(x)"),
            (["2*log(x) = 4", "log(x^2) = 4", "x^2 = 10^4", "x = ±100", "x = 100"], "write log10(...)"),
            (["x = 6170", "x = 6200"], "if it is, write ≈"),
            (["1/2x = 3", "x = 1/6"], "ambiguous"),
            (["sinx = 1/2", "x = pi/6"], "write sin(x)"),
            (["x^2 + x + 1 = 0", "x = (-1 ± sqrt(-3))/2"], "is not a real number"),
        ):
            result = _check(steps)
            self.assertEqual(result["verdict"], "undecided", f"{steps}: {result['summary']}")
            self.assertIn(reason, result["summary"])

    def test_formulas(self) -> None:
        for steps, given, verdict in (
            (["v = u + a*t", "v - u = a*t", "t = (v - u)/a"], None, "equivalent"),
            (["v = u + a*t", "t = v - u/a"], None, "not_equivalent"),
            (["A = pi*r^2", "r = sqrt(A/pi)"], None, "undecided"),
            (["A = pi*r^2", "r = sqrt(A/pi)"], ["r > 0"], "equivalent"),
            (["y = e^(k*x)", "ln(y) = k*x", "x = ln(y)/k"], None, "equivalent"),
            (["p = 1/(1 + e^(-(a + b*x)))", "ln(p/(1 - p)) = a + b*x"], None, "equivalent"),
            (["|x - a| < b", "x < a + b"], None, "not_equivalent"),
            (["a*x^2 + b*x + c = 0", "x = (-b ± sqrt(b^2 - 4*a*c))/(2*a)"], None, "equivalent"),
            (["1/f = 1/u + 1/v", "f = u + v"], None, "not_equivalent"),
            (["a*x > b", "x < b/a"], ["a < 0"], "equivalent"),
            (["x*y = 2*y", "x = 2"], None, "not_equivalent"),
            (["x + y = 5", "x - y = 1", "2x = 6"], None, "undecided"),
            (["A = pi*r^2", "A = pi*2^2", "A = 4*pi"], None, "undecided"),
            (["f(x) = 2x + 1", "f(x) = 7", "x = 3"], None, "undecided"),
            (["y = 2x + 3", "x = 2y + 3", "y = (x - 3)/2"], None, "undecided"),
            (["a^2 = b^2", "a = b"], ["a > 0", "b > 0"], "equivalent"),
            (["x*y = x^2", "y = x"], None, "not_equivalent"),
            (["y = |x - 3|", "y = x - 3"], None, "not_equivalent"),
            (["y = |x - 3|", "y = x - 3"], ["x >= 3"], "equivalent"),
        ):
            result = _check(steps, given)
            self.assertEqual(result["verdict"], verdict, f"{steps}: {result['summary']}")
            json.dumps(result)

    def test_refusals(self) -> None:
        for steps, given, message in (
            (["E = 2*3", "E = 7"], None, "E is read as the number e"),
            (["x^2 = -1", "x = i"], None, "i is the imaginary unit"),
            (["x = 2", "x = 2, x = 3"], None, "not with commas"),
            (["log_2(x) = 3", "x = 8"], None, "write log(x, 2)"),
            (["foo(x) = 3", "x = 3"], None, "foo is no function known here"),
            (["[x+1]*2 = 6", "x = 2"], None, "write ( and )"),
            (["x = 1", "x = 1"], ["x > 0 and x < 0"], "no x satisfies the conditions"),
        ):
            result = StepChecker.check_steps(steps, given)
            self.assertTrue(isinstance(result, str) and result.startswith("Error: "), f"{steps}: {result}")
            self.assertIn(message, result)

    def test_result_is_plain_json(self) -> None:
        result = json.loads(json.dumps(_check(["x^2 = 4x", "x = 4"])))
        self.assertEqual(result["solutions"], "x = 0 or x = 4")
        self.assertEqual(result["steps"][0]["lost"], "x = 0")
