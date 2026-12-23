"""Tests for check_steps on rearranged formulas (utils.cas.formula_checker) in CPython.

relation_steps_harness stands in for math.js; client_tests/test_relation_steps.py runs some of
these in the browser.
"""

from __future__ import annotations

import re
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
    (["f(x) = x^2 - 4x + 3", "f(x) = (x-2)^2 - 1", "f(x) = (x-1)*(x-3)"], None),
    # right for a length, a time or a speed
    (["A = pi*r^2", "r^2 = A/pi", "r = sqrt(A/pi)"], ["r > 0"]),
    (["T = 2*pi*sqrt(L/g)", "T^2 = 4*pi^2*L/g", "g = 4*pi^2*L/T^2"], ["T > 0"]),
    (["m*g*h = m*v^2/2", "v = sqrt(2*g*h)"], ["v > 0", "m > 0"]),
    (["a*x > b", "x > b/a"], ["a > 0"]),
    (["a*x > b", "x < b/a"], ["a < 0"]),
    (["3x - 4y < 8", "-4y < 8 - 3x", "y > -2 + 3x/4"], None),
    (["a*x - b < c*x + d", "x < (b+d)/(a-c)"], ["a - c > 0"]),
    (["a > b", "a - c > b - c"], None),
    (["y = |x - 3|", "y = x - 3"], ["x >= 3"]),
    (["d = |v1 - v2|", "d = v1 - v2"], ["v1 > v2"]),
    (["q*v*B = m*v^2/r", "q*B = m*v/r", "v = q*B*r/m"], ["v > 0"]),
    (["y = A*sin(w*t)", "t = asin(y/A)/w"], ["-pi/2 <= w*t <= pi/2"]),
    # names, not products with e or cos(t)
    (["ve = sqrt(2*G*M/r)", "ve^2 = 2*G*M/r", "r = 2*G*M/ve^2"], None),
    (["profit = revenue - cost", "cost = revenue - profit"], None),
    # logarithms of a formula, whose left side comes out large or beside a limit
    (["A = P*(1 + r/n)^(n*t)", "A/P = (1 + r/n)^(n*t)", "ln(A/P) = n*t*ln(1 + r/n)"], None),
    (["A = P*(1 + r)^t", "ln(A) = ln(P) + t*ln(1 + r)", "ln(A) - ln(P) = t*ln(1 + r)"], None),
    (["T = Ta + (T0 - Ta)*e^(-k*t)", "ln((T - Ta)/(T0 - Ta)) = -k*t"], None),
    (["p = 1/(1 + e^(-(a + b*x)))", "ln(p/(1 - p)) = a + b*x"], None),
    (["F = 1 - e^(-L*x)", "1 - F = e^(-L*x)", "ln(1 - F) = -L*x"], None),
    (["y = 10^(m*x + b)", "log10(y) = m*x + b"], None),
    (["a^x > b", "x > ln(b)/ln(a)"], ["a > 1"]),
    (["a^x > b", "x < ln(b)/ln(a)"], ["0 < a < 1", "b > 0"]),
    # an inequality is checked for x
    (["sqrt(x - a) < b", "a <= x < a + b^2"], ["b > 0"]),
    (["|x - a| < b", "a - b < x < a + b"], None),
    (["(x-a)*(x-b) < 0", "a < x < b"], ["a < b"]),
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
    (["c^2 = a^2 + b^2", "b^2 = a^2 - c^2", "b = sqrt(a^2 - c^2)"], None, 2, "loses_solutions"),
    # the letter left out cancels, so no value put in for it explains the difference
    (["m*g*h = m*v^2/2", "v = sqrt(g*h/2)"], None, 2, "not_equivalent"),
    (["x^2 + b*x + c = 0", "x = (-b + sqrt(b^2 - 4*c))/2"], None, 2, "loses_solutions"),
    # dividing by the unknown, and by one of two unknowns
    (["a*x^2 = b*x", "a*x = b", "x = b/a"], None, 2, "loses_solutions"),
    (["x*y = 2*y", "x = 2"], None, 2, "loses_solutions"),
    (["(x-1)*(y-5) = 0", "x = 1"], None, 2, "loses_solutions"),
    (["x*y = x^2", "y = x"], None, 2, "loses_solutions"),
    (["x^2 + x*y = 0", "x*(x+y) = 0", "x + y = 0", "y = -x"], None, 3, "loses_solutions"),
    (["(x-2)*y = (x-2)*(x+1)", "y = x + 1"], None, 2, "loses_solutions"),
    (["F = 1 - e^(-L*x)", "ln(1 - F) = L*x"], None, 2, "loses_solutions"),
    (["|x - a| < b", "x < a + b"], None, 2, "gains_solutions"),
    (["x/2 + y/3 < 1", "2x + 3y < 6"], None, 2, "loses_solutions"),  # they agree for y = 1.2
    (["dv = ve*ln(m0/mf)", "mf = m0*e^(dv/ve)"], None, 2, "not_equivalent"),
    (["|x - a| < b", "x < a + b"], ["a > 0", "b > 0"], 2, "gains_solutions"),
    # sqrt(f^2) and |f| are f only where f is not negative
    (["y = |x - 3|", "y = x - 3"], None, 2, "loses_solutions"),
    (["y = |2x - 1|", "y = 2x - 1"], ["x > 0"], 2, "loses_solutions"),
    (["y = sqrt(x^2 - 6x + 9)", "y = sqrt((x-3)^2)", "y = x - 3"], None, 3, "loses_solutions"),
]

UNDECIDED: List[Tuple[Steps, Given, str]] = [
    (["A = pi*r^2", "r = sqrt(A/pi)"], None, "pass ['r > 0'] in given"),
    (["a*x > b", "x > b/a"], None, "pass ['a > 0'] in given"),
    (["a*x > b", "x < b/a"], None, "such as 'a > 0' or 'a < 0'"),
    (["a^x > b", "x > ln(b)/ln(a)"], None, "pass 'a > 1' or 'a < 1'"),
    (["a*q^n < b", "q^n < b/a", "n > ln(b/a)/ln(q)"], ["a > 0", "b > 0"], "pass 'q > 1' or 'q < 1'"),
    (["a*x - b < c*x + d", "x < (b+d)/(a-c)"], None, "such as 'a-c > 0' or 'a-c < 0'"),
    (["q*v*B = m*v^2/r", "q*B = m*v/r", "v = q*B*r/m"], None, "pass ['v > 0'] in given"),
    (["y = A*sin(w*t)", "t = asin(y/A)/w"], None, "such as '-pi/2 <= w*t <= pi/2'"),
    (["v = u + a*t", "v = 2 + 3*4", "v = 14"], None, "if a value was put in, pass it in given"),
    (["y = m*x + b", "x = (y - q)/m"], None, "q is not in the steps before"),
    # the value put in is a number of the formula already
    (["A = pi*r^2", "A = pi*2^2", "A = 4*pi"], None, "pass it in given, such as ['r = ...']"),
    (["y = 2x + 1", "1 = 2x + 1", "x = 0"], None, "pass it in given, such as ['y = ...']"),
    (["V = I*R", "I = V/R", "I = 12/4", "I = 3"], None, "pass it in given, such as ['R = ...', 'V = ...']"),
    (["x + y = 5", "x - y = 1", "2x = 6", "x = 3"], None, "another equation of a system"),
    (["y = x^2", "y = x + 2", "x^2 = x + 2", "x = 2 or x = -1"], None, "another equation of a system"),
    (["2x + y = 7", "y = 7 - 2x", "x - (7 - 2x) = 2", "3x = 9", "x = 3"], None, "it has no y any more"),
    (["F = k*x", "W = k*x^2/2", "W = F*x/2"], None, "W is not in the steps before"),
    (["y = 2x + 3", "x = 2y + 3", "y = (x - 3)/2"], None, "start at step 2"),
    (["f(x) = 2x + 1", "f(x) = 7", "x = 3"], None, "write y for the value of the function"),
    (["f(x) = x^2", "f(-x) = -x^2"], None, "write y for the value of the function"),
    (["A + B = 90", "sin(A) = cos(B)"], None, "angles are in radians"),
    # the last step is a real number only where step 1 has no solution
    (["c^2 = a^2 + b^2", "b = sqrt(a^2 - c^2)"], ["b > 0"], "is not a real number"),
    (["P*V = n*R*T", "T = PV/(n*R)"], None, "write P*V"),
    (["PV = nRT", "T = PV/(nR)"], None, "write n*R*T"),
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

    def test_the_condition_to_pass_settles_the_step(self) -> None:
        for steps, given in (
            (["n = (z*s/d)^2", "sqrt(n) = z*s/d", "d = z*s/sqrt(n)"], ["d > 0"]),
            (["F1/F2 = (r2/r1)^2", "r2 = r1*sqrt(F1/F2)"], None),
            (["a^2 = b^2", "a = b"], ["a > 0"]),
            (["x^2/a^2 + y^2/b^2 = 1", "y = b*sqrt(1 - x^2/a^2)"], ["y > 0"]),
        ):
            with self.subTest(steps=steps):
                summary = _judged(steps, given)["summary"]
                proposed = re.search(r"if that is meant, pass \[(.*?)\]", summary)
                self.assertIsNotNone(proposed, summary)
                conditions = re.findall(r"'(.*?)'", proposed.group(1) if proposed else "")
                result = _judged(steps, (given or []) + conditions)
                self.assertEqual(result["verdict"], "equivalent", result["summary"])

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
            (["a*b = a^2", "b = a"], None, "Assumes a != 0."),
            (["(a - b)*x = a^2 - b^2", "x = a + b"], None, "Assumes b != a."),
        ):
            with self.subTest(steps=steps):
                self.assertIn(note, _judged(steps, given)["notes"])
        for condition in ("a > 0", "a != 0"):
            self.assertEqual(
                _judged(["v = u + a*t", "t = (v - u)/a"], [condition])["notes"],
                ["Checked for t, with sample values for a, u and v."],
            )

    def test_an_equation_in_given_is_solved_for_a_letter(self) -> None:
        steps = ["A = x*y", "A = x*(10 - x)"]
        self.assertIn("solve it for one of them", str(check(steps, ["x + y = 10"])))
        self.assertEqual(_judged(steps, ["y = 10 - x"])["verdict"], "equivalent")

    def test_a_glued_product_with_a_given_value_is_refused(self) -> None:
        self.assertIn(
            "write the product as a*x", str(check(["ax + b = c", "x = (c-b)/a"], ["a = 2", "b = 1", "c = 7"]))
        )


if __name__ == "__main__":
    unittest.main()
