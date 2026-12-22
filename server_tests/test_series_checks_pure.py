"""Tests for utils.cas.series_checks (is a polynomial a function's Taylor polynomial?) and the
taylor_polynomial tool's remainder notes (utils.cas.taylor.remainder_note).

The browser evaluates the expressions with math.js; here compile_expression's Python
evaluators stand in for it (a complex or failed value is undefined).
"""

from __future__ import annotations

import math
import unittest
from typing import Optional, cast

from server_tests import client_renderer  # noqa: F401  (browser stub, so compiled_expression imports)
from expressions.compiled_expression import compile_expression
from utils.cas.series_checks import (
    RealFunction,
    divergence_verdict,
    numeric_sum_verdict,
    series_estimate,
    series_verdict,
    symbolic_sum_verdict,
    taylor_matches,
)
from utils.cas.taylor import remainder_note

EXP_10 = "+".join(f"x^{k}/{math.factorial(k)}" for k in range(11))


def _function(text: str) -> RealFunction:
    bound = compile_expression(text, ("x",)).bind()

    def evaluate(x: float) -> Optional[float]:
        try:
            value = bound(x)
        except (ArithmeticError, ValueError, TypeError):
            return None
        if isinstance(value, complex):
            return None
        return float(value)

    return evaluate


def _matches(function: str, polynomial: str, center: float, order: int) -> Optional[bool]:
    return cast(Optional[bool], taylor_matches(_function(function), _function(polynomial), center, order))


class TestTaylorMatches(unittest.TestCase):
    def test_confirms_taylor_polynomials(self) -> None:
        for function, polynomial, center, order in (
            ("e^x", "1 + x + x^2/2 + x^3/6 + x^4/24", 0.0, 4),
            ("e^x", EXP_10, 0.0, 10),
            ("e^x", "1", 0.0, 0),
            ("sin(x)", "x - x^3/6 + x^5/120", 0.0, 5),
            ("ln(x)", "(x-1) - (x-1)^2/2 + (x-1)^3/3", 1.0, 3),
            ("cos(x)", "sqrt(2)/2 - sqrt(2)*(x-pi/4)/2 - sqrt(2)*(x-pi/4)^2/4", math.pi / 4, 2),
            ("e^x", "exp(-1) + (x+1)*exp(-1) + (x+1)^2*exp(-1)/2 + (x+1)^3*exp(-1)/6", -1.0, 3),
            ("sqrt(x)", "2 + (x-4)/4 - (x-4)^2/64 + (x-4)^3/512", 4.0, 3),
            # a small radius of convergence (0.2): the ratios are read close to the centre
            ("1/(1+25x^2)", "1 - 25*x^2 + 625*x^4", 0.0, 4),
            ("1/(1-x)", "+".join(f"x^{k}" for k in range(11)), 0.0, 10),
            # removable at the centre: math.js gives NaN there, the sides decide
            ("sin(x)/x", "1 - x^2/6 + x^4/120", 0.0, 4),
            # far from 0, with large values
            ("e^x", "e^100*(1 + (x-100) + (x-100)^2/2)", 100.0, 2),
            ("sin(x)", "sin(1000) + cos(1000)*(x-1000)", 1000.0, 1),
            # exact: the error is rounding at every step
            ("x^3+2x", "3 + 5*(x-1) + 3*(x-1)^2 + (x-1)^3", 1.0, 5),
            # smooth to the order only
            ("abs(x)^3", "0", 0.0, 2),
            # exact on the right; on the left the errors break off at x = 0, where abs turns
            ("abs(x)", "1 + (x-1)", 1.0, 3),
            ("max(x, 0)", "x", 1.0, 2),
            # cancellation in f: e^h rounds to 1 + h at small h, after the errors settled
            ("(e^x-1)/x", "1 + x/2", 0.0, 1),
            ("(e^x-1)/x", "1 + x/2 + x^2/6 + x^3/24 + x^4/120 + x^5/720", 0.0, 5),
            ("(1-cos(x))/x^2", "1/2 - x^2/24 + x^4/720", 0.0, 4),
            ("x/(e^x-1)", "1 - x/2 + x^2/12", 0.0, 2),
            ("(x^3-1)/(x-1)", "3 + 3*(x-1) + (x-1)^2", 1.0, 3),
            ("(sqrt(1+x)-1)/x", "1/2 - x/8 + x^2/16", 0.0, 2),
            # rounding in f that grows toward the centre, or a value that stops changing
            ("(1-cos(x))/x^2", "1/2 - x^2/24", 0.0, 2),
            ("(1-cos(x))/x^2", "1/2 - x^2/24", 0.0, 3),
            ("(cosh(x)-1)/x^2", "1/2 + x^2/24", 0.0, 3),
            ("(2^x-1)/x", "0.6931471805599453", 0.0, 0),
            ("(2^x-1)/x", "0.6931471805599453 + 0.2402265069591007*x", 0.0, 1),
            ("sin(x)/(x-pi)", "-1 + (x-pi)^2/6", math.pi, 1),
            ("(1-cos(x^2))/x^4", "1/2 - x^4/24", 0.0, 4),
            ("(sec(x)-1)/x^2", "1/2 + 5*x^2/24", 0.0, 3),
        ):
            with self.subTest(function=function, center=center, order=order):
                self.assertIs(_matches(function, polynomial, center, order), True)

    def test_refutes_a_wrong_coefficient_at_each_degree(self) -> None:
        correct = [1.0 / math.factorial(k) for k in range(6)]
        for wrong in range(6):
            coefficients = list(correct)
            coefficients[wrong] *= 1.5
            polynomial = "+".join(f"{value!r}*x^{k}" for k, value in enumerate(coefficients))
            with self.subTest(wrong=wrong):
                self.assertIs(_matches("e^x", polynomial, 0.0, 5), False)
        self.assertIs(_matches("e^x", EXP_10.replace("x^10/3628800", "x^10/362880"), 0.0, 10), False)
        self.assertIs(_matches("ln(x)", "(x-1) - (x-1)^2/2 + (x-1)^3/4", 1.0, 3), False)
        self.assertIs(_matches("e^x", "2", 0.0, 0), False)
        # wrong coefficients of a quotient with cancellation
        self.assertIs(_matches("(e^x-1)/x", "1 + x/3", 0.0, 1), False)
        self.assertIs(_matches("(1-cos(x))/x^2", "1/2 - x^2/12", 0.0, 2), False)
        self.assertIs(_matches("(2^x-1)/x", "0.6931471805599453 + 0.3*x", 0.0, 1), False)
        # a wrong constant whose error passes through 0 (|e^x - 1.1 - x|) is not passed
        self.assertIsNot(_matches("e^x", "1.1 + x", 0.0, 1), True)
        # a polynomial at the wrong centre
        self.assertIs(_matches("sin(x)", "x - x^3/6", 1.0, 3), False)

    def test_undecided_when_the_errors_do_not_tell(self) -> None:
        # flat at 0: the error falls off faster than any power, then is lost in rounding
        self.assertIsNone(_matches("exp(-1/x^2)", "0", 0.0, 4))
        # undefined on both sides of the centre
        self.assertIsNone(_matches("sqrt(-x^2-1)", "0", 0.0, 2))

    def test_only_one_side_defined(self) -> None:
        # ln(x) is defined right of 1 to x = 9 and left of it down to 0: both sides run;
        # sqrt(x - 1) near 1 is undefined on the left, and the right side decides
        self.assertIs(_matches("sqrt(x-1)^2", "(x-1)", 1.0, 1), True)


class TestSumChecks(unittest.TestCase):
    """Closed forms of sums against the sums of their terms."""

    def test_numeric_bounds(self) -> None:
        self.assertTrue(numeric_sum_verdict(338350.0, lambda k: float(k * k), 1, 100))
        self.assertFalse(numeric_sum_verdict(338351.0, lambda k: float(k * k), 1, 100))
        self.assertTrue(numeric_sum_verdict(0.0, lambda k: float(k), 5, 4))  # empty
        harmonic = math.fsum(1 / k for k in range(1, 100001))
        self.assertTrue(numeric_sum_verdict(harmonic, lambda k: 1 / k, 1, 100000))
        self.assertIsNone(numeric_sum_verdict(1.0, lambda k: None if k == 3 else 1.0, 1, 5))

    def test_symbolic_bound(self) -> None:
        def squares(n: int) -> float:
            return n * (n + 1) * (2 * n + 1) / 6

        def square(k: int, n: int) -> float:
            return float(k * k)

        def one(n: int) -> float:
            return 1.0

        def upper(n: int) -> float:
            return float(n)

        self.assertTrue(symbolic_sum_verdict(squares, square, one, upper))
        self.assertFalse(symbolic_sum_verdict(lambda n: squares(n) + (n > 40), square, one, upper))
        self.assertFalse(symbolic_sum_verdict(lambda n: n * (2 * n * n + 3 * n - 1) / 6, square, one, upper))
        # n - 1 as the upper bound, and n/2, which is a whole number for even n only
        self.assertTrue(symbolic_sum_verdict(lambda n: squares(n - 1), square, one, lambda n: float(n - 1)))
        self.assertTrue(symbolic_sum_verdict(lambda n: squares(n / 2), square, one, lambda n: n / 2))
        # the bound symbol in the term: k/n from 1 to n is (n + 1)/2
        self.assertTrue(symbolic_sum_verdict(lambda n: (n + 1) / 2, lambda k, n: k / n, one, upper))
        self.assertIsNone(symbolic_sum_verdict(lambda n: None, square, one, upper))

    def test_infinite_sums(self) -> None:
        for term, low, value in (
            (lambda k: 1 / k**2, 1, math.pi**2 / 6),
            (lambda k: 1 / k**4, 1, math.pi**4 / 90),
            (lambda k: (-1) ** (k + 1) / k, 1, math.log(2)),
            (lambda k: (-1) ** k / (2 * k + 1), 0, math.pi / 4),
            (lambda k: 0.5**k, 0, 2.0),
            (lambda k: k / 2**k, 1, 2.0),
            (lambda k: 1 / (k * k + 1), 0, 0.5 + math.pi / (2 * math.tanh(math.pi))),
            (lambda k: (-0.95) ** k / k, 1, -math.log(1.95)),
        ):
            estimate = series_estimate(term, low)
            assert estimate is not None
            with self.subTest(value=value):
                self.assertTrue(series_verdict(value, estimate))
                self.assertFalse(series_verdict(value * (1 + 1e-4), estimate))
                self.assertFalse(series_verdict(value + 1e-3, estimate))
                self.assertFalse(series_verdict(value + 1e-5, estimate))

    def test_slowly_oscillating_series_are_not_refuted(self) -> None:
        for term, low, value in (
            (lambda k: math.sin(k) / k, 1, (math.pi - 1) / 2),
            (lambda k: math.cos(k) / k**2, 1, math.pi**2 / 6 - math.pi / 2 + 0.25),
            (lambda k: math.sin(k) / k**2, 1, 1.0139591323607685),
            (lambda k: math.sin(math.pi * k / 2) / k, 1, math.pi / 4),
            (lambda k: 0.999**k, 0, 1000.0),
            (lambda k: (-1) ** k / math.sqrt(k), 1, -0.6048986434216303),
        ):
            estimate = series_estimate(term, low)
            assert estimate is not None
            with self.subTest(value=value):
                self.assertIsNot(series_verdict(value, estimate), False)

    def test_terms_that_overflow_after_the_sum_settled(self) -> None:
        def term(k: int) -> float:  # 3.1^k/k! as math.js gives it: 0 once k! overflows, NaN past 3.1^k's overflow
            if k > 600:
                return math.nan
            return 3.1**k / math.factorial(k) if k < 171 else 0.0

        estimate = series_estimate(term, 0)
        assert estimate is not None
        self.assertTrue(series_verdict(math.exp(3.1), estimate))
        self.assertIsNone(series_estimate(lambda k: math.inf if k == 5 else 1.0 / (k + 1) ** 2, 0))

    def test_slow_series_are_not_judged(self) -> None:
        # the extrapolated sum of 1/k^1.1 is still off by 6e-6
        estimate = series_estimate(lambda k: k**-1.1, 1)
        assert estimate is not None
        self.assertIsNone(series_verdict(10.584448464950810, estimate))
        self.assertIsNone(series_verdict(10.584448464950810 + 1e-5, estimate))

    def test_divergence(self) -> None:
        for term, low, limit in (
            (lambda k: 1 / k, 1, "Infinity"),
            (lambda k: float(k * k), 1, "Infinity"),
            (lambda k: float((-1) ** k), 0, None),
            (lambda k: float((-1) ** k * k), 0, None),
            (lambda k: k**-0.5, 1, None),
            (lambda k: 1 / (k * math.log(k)), 2, None),
        ):
            estimate = series_estimate(term, low)
            assert estimate is not None
            with self.subTest(limit=limit, low=low):
                self.assertIsNone(divergence_verdict(limit, estimate))
        converging = series_estimate(lambda k: 1 / k**2, 1)
        assert converging is not None
        self.assertFalse(divergence_verdict("Infinity", converging))
        falling = series_estimate(lambda k: -float(k), 1)
        assert falling is not None
        self.assertFalse(divergence_verdict("Infinity", falling))


class TestRemainderNote(unittest.TestCase):
    BASE = {"center": "0", "base": "x", "lookahead": 8}

    def test_next_term(self) -> None:
        note = remainder_note(dict(self.BASE, next_term="-x^7/5040"), "x")
        self.assertEqual(note, "Near x = 0 the error is about -x^7/5040 (it grows away from 0).")

    def test_exact(self) -> None:
        note = remainder_note(dict(self.BASE, exact=True, next_term=None), "x")
        self.assertEqual(note, "Exact: the function is its own Taylor polynomial of this order.")

    def test_no_term_within_the_lookahead(self) -> None:
        note = remainder_note({"center": "1", "base": "(x-1)", "lookahead": 8, "next_term": None}, "x")
        self.assertEqual(
            note,
            "There are no further nonzero terms up to (x-1)^8, so near x = 1 the error is smaller than that power.",
        )

    def test_flat_and_one_sided(self) -> None:
        self.assertIn(
            "near x = 0 it is smaller than any", remainder_note(dict(self.BASE, flat=True, next_term=None), "x")
        )
        self.assertIn("not smooth", remainder_note(dict(self.BASE, one_sided=True, next_term=None), "x"))


if __name__ == "__main__":
    unittest.main()
