"""Tests for partial fractions in the expand tool (expand with a variable, utils.cas.partial_fractions).

TestPartialFractionsSympy pins SymPy's decompositions; TestPartialFractionsWithoutSympy pins
what happens with no engine: an error.
"""

from __future__ import annotations

import unittest

from utils.cas.rewrites import expand
from utils.cas.partial_fractions import UNCHANGED_NOTE, PartialFractions

from .cas_engines import WithoutSympy


class TestPartialFractionsSympy(unittest.TestCase):
    def test_partial_fractions(self) -> None:
        self.assertEqual(expand("2/(x^2-1)", "x"), "1/(x-1) - 1/(x+1)")
        self.assertEqual(expand("(3x+5)/((x+1)(x+2))", "x"), "2/(x+1) + 1/(x+2)")
        self.assertEqual(expand("(x^2+1)/(x-1)", "x"), "x + 1 + 2/(x-1)")
        # x(x^2+1) is a product, as the solve tool reads it
        self.assertEqual(expand("1/(x(x^2+1))", "x"), "1/x - x/(x^2+1)")
        self.assertEqual(expand("1/(t^2-t)", "t"), "-1/t + 1/(t-1)")

    def test_single_fraction_is_noted(self) -> None:
        self.assertEqual(expand("1/(x^2-2)", "x"), "1/(x^2-2)" + UNCHANGED_NOTE)

    def test_a_spurious_variable_keeps_the_ordinary_expansion(self) -> None:
        # a polynomial, a second variable, a variable the expression lacks, a non-rational function
        self.assertEqual(expand("(x + 1)^2", "x"), expand("(x + 1)^2"))
        self.assertEqual(expand("(x+1)/(x*y)", "x"), expand("(x+1)/(x*y)"))
        self.assertEqual(expand("(a+b)^2", "x"), expand("(a+b)^2"))
        self.assertEqual(expand("sin(x)/(x+1)", "x"), expand("sin(x)/(x+1)"))
        self.assertEqual(expand("(x + 1)^2", ""), expand("(x + 1)^2"))

    def test_refusals(self) -> None:
        self.assertIn("degree up to 10", expand("1/(x^12-1)", "x"))
        self.assertIn("sin(x)", expand("1/(sinx+1)", "x"))

    def test_a_refuted_result_is_an_error(self) -> None:
        original = PartialFractions._ask_sympy
        try:
            PartialFractions._ask_sympy = staticmethod(  # type: ignore[method-assign]
                lambda expression, variable: {"result": {"fractions": "1/(x-1) + 1/(x+1)", "unchanged": False}}
            )
            result = expand("2/(x^2-1)", "x")
        finally:
            PartialFractions._ask_sympy = original  # type: ignore[method-assign]
        self.assertTrue(result.startswith("Error:"), result)
        self.assertIn("numeric check", result)


class TestPartialFractionsWithoutSympy(unittest.TestCase):
    def test_a_ratio_of_polynomials_needs_sympy(self) -> None:
        with WithoutSympy():
            result = expand("2/(x^2-1)", "x")
        self.assertTrue(result.startswith("Error:"), result)
        self.assertIn("SymPy", result)

    def test_refuses_an_ambiguous_division(self) -> None:
        result = expand("(3x+5)/(x+1)(x+2)", "x")
        self.assertTrue(result.startswith("Error:"), result)
        self.assertIn("ambiguous", result)
        self.assertIn("((x+1)(x+2))", result)

    def test_anything_else_is_expanded_as_usual(self) -> None:
        self.assertEqual(expand("(x + 1)^2", "x"), "x^2+2*x+1")
        self.assertEqual(expand("(x+1)/(x*y)", "x"), expand("(x+1)/(x*y)"))
        self.assertEqual(expand("(x + 1)^2", None), "x^2+2*x+1")

    def test_expansion_needs_sympy(self) -> None:
        with WithoutSympy():
            result = expand("(x + 1)^2", "x")
        self.assertTrue(result.startswith("Error: expand("), result)
        self.assertIn("needs SymPy, and the server's SymPy engine is not available", result)

    def test_rationalize_reads_ratios_of_polynomials(self) -> None:
        self.assertTrue(PartialFractions._is_rational_in("2/(x^2-1)", "x"))
        self.assertTrue(PartialFractions._is_rational_in("e/(x-pi)", "x"))
        self.assertFalse(PartialFractions._is_rational_in("(x+1)^2", "x"))
        self.assertFalse(PartialFractions._is_rational_in("sin(x)/(x+1)", "x"))
        self.assertFalse(PartialFractions._is_rational_in("(x+1)/(x*y)", "x"))
