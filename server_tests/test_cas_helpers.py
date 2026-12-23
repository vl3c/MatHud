"""Server tests for the pure-Python CAS helpers: utils.cas.cas_text and utils.cas.cas_numeric."""

from __future__ import annotations

import cmath
import math
import os
import sys
import unittest
from typing import List, Optional, Sequence

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static", "client"))

from utils.cas.cas_numeric import (  # noqa: E402
    adaptive_integral,
    distinct_values,
    format_complex,
    format_number,
    polynomial_roots,
    snap,
)
from utils.cas.cas_text import (  # noqa: E402
    ambiguous_division,
    decomposes,
    find_closing_parenthesis,
    has_inequality,
    glued_call,
    glued_factorial,
    glued_index,
    insert_implicit_products,
    insert_letter_call_products,
    misspellings,
    names_in,
    parse_interval,
    replace_name,
    split_relation,
    split_top_level_commas,
    split_top_level_terms,
    sum_call,
)


class TestInequalityText(unittest.TestCase):
    FUNCTIONS = ("sin", "exp", "abs", "log", "sqrt")

    def test_letter_call_products(self) -> None:
        cases = {
            "x(x+2)": "x*(x+2)",
            "2a(b+1)": "2a*(b+1)",
            "(x+1)x(x-1)": "(x+1)x*(x-1)",
            "θ(θ+1)": "θ*(θ+1)",
            "e(x+1)": "e*(x+1)",
            "exp(x) + sin (x)": "exp(x) + sin (x)",
            "x2(3)": "x2(3)",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(insert_letter_call_products(text, self.FUNCTIONS), expected)

    def test_implicit_products(self) -> None:
        cases = {
            "(x-1)(x+2)": "(x-1)*(x+2)",
            "(x-2)^2 (x+1)": "(x-2)^2*(x+1)",
            "abs(x-1)(x+1)": "abs(x-1)*(x+1)",
            "(x+1)x": "(x+1)*x",
            "(x+1)2": "(x+1)*2",
            "(x+1) e^x": "(x+1)*e^x",
            "1e5 x": "1e5*x",
            "2.5 (x+1)": "2.5*(x+1)",
            # unchanged: a number directly before a name, exponents, names with digits, operators
            "2x": "2x",
            "2(x+1)": "2(x+1)",
            "1e-5": "1e-5",
            "x2 + 1": "x2 + 1",
            "(x+1) + 2": "(x+1) + 2",
            "sin(x)^2": "sin(x)^2",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(insert_implicit_products(text), expected)

    def test_split_relation(self) -> None:
        self.assertEqual(split_relation("x^2 - 5x + 6 < 0"), (["x^2 - 5x + 6", "0"], ["<"]))
        self.assertEqual(split_relation("1 < 2x+1 <= 5"), (["1", "2x+1", "5"], ["<", "<="]))
        self.assertEqual(split_relation("x => 2"), (["x", "2"], [">="]))
        self.assertEqual(split_relation("x =< 2"), (["x", "2"], ["<="]))
        self.assertEqual(split_relation("5 >= x > 1"), (["5", "x", "1"], [">=", ">"]))

    def test_split_relation_refusals(self) -> None:
        cases = {
            "x != 2": "exclude its roots",
            "x == 2": "single '='",
            "x > 1 and x < 5": "on its own",
            "x < 1 or x > 3": "on its own",
            "1 < x > 0": "point the same way",
            "1 < x < 2 < 3": "at most two signs",
            "x = 2 < 3": "'='",
            "< 2": "missing",
            "x + 2": "needs one of",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    split_relation(text)
                self.assertIn(message, str(caught.exception))

    def test_split_top_level_terms(self) -> None:
        cases = {
            "x^3 - 2x^2 + x": [(1, "x^3"), (-1, "2x^2"), (1, "x")],
            "exp(2x) - 3exp(x) + 2": [(1, "exp(2x)"), (-1, "3exp(x)"), (1, "2")],
            "-x": [(-1, "x")],
            "-(x) - -1": [(-1, "(x)"), (1, "1")],
            "1e-10*(x-2)": [(1, "1e-10*(x-2)")],
            "1.5e+3 - x": [(1, "1.5e+3"), (-1, "x")],
            "2e-x": [(1, "2e"), (-1, "x")],
            "x^-1 - 1": [(1, "x^-1"), (-1, "1")],
            "2*-x+3": [(1, "2*-x"), (1, "3")],
            "abs(x-1) + abs(x+1)": [(1, "abs(x-1)"), (1, "abs(x+1)")],
            "x²-1": [(1, "x²"), (-1, "1")],
            "5": [(1, "5")],
            "x +": [(1, "x +")],
            "(x - 1": [(1, "(x - 1")],
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(split_top_level_terms(text), expected)

    def test_parse_interval(self) -> None:
        self.assertEqual(parse_interval("[0, 2*pi]"), ("0", "2*pi", True, True))
        self.assertEqual(parse_interval("(0, 2pi)"), ("0", "2pi", False, False))
        self.assertEqual(parse_interval(" [0, 2*pi) "), ("0", "2*pi", True, False))
        self.assertEqual(parse_interval("(0, 1]"), ("0", "1", False, True))
        self.assertEqual(parse_interval("0, 1"), ("0", "1", True, True))
        self.assertEqual(parse_interval("0, f(1)"), ("0", "f(1)", True, True))
        self.assertEqual(parse_interval("(1+2), 3"), ("(1+2)", "3", True, True))
        for text in ("[0, 1", "0", "[0, 1, 2]", "", "[, 1]"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_interval(text)


class TestMisspellings(unittest.TestCase):
    """Calculator spellings the tools refuse, with the standard form to write; never rewritten."""

    UNARY = ("sin", "cos", "tan", "sec", "ln", "log", "exp", "sqrt", "abs", "sech", "sine")
    GLUED = ("sin", "cos", "ln", "log", "sqrt", "sinh", "asinh", "sec", "cot")
    FUNCTIONS = ("sech", "coth", "csch", "asinh", "re", "sinc")

    def _reasons(self, text: str, keep: Sequence[str] = ()) -> List[str]:
        return [m.reason for m in misspellings(text, self.UNARY, self.GLUED, self.FUNCTIONS, keep)]

    def test_functions_without_parentheses(self) -> None:
        cases = {
            "sin x": ["sin needs parentheses; write sin(x)"],
            "sin 2x": ["sin needs parentheses; write sin(2x)"],
            "sin pi x": ["sin needs parentheses; write sin(pi*x)"],
            "x ln x": ["ln needs parentheses; write ln(x)"],
            "sin^2 x": ["sin needs parentheses; write sin^2(x)"],
            "sin^-1 x": ["sin needs parentheses; write sin^-1(x)"],
            "sin": ["sin needs parentheses; write sin(x)"],
            "sin*x": ["sin needs parentheses; write sin(x)"],
            "sech x": ["sech needs parentheses; write sech(x)"],
            "sine x": ["sine needs parentheses; write sine(x)"],
            "sin 2 x": ["sin needs parentheses; write sin(2*x)"],
            "sin x/2": ["sin needs parentheses around its argument; write sin(...)"],
            "sin 2*x": ["sin needs parentheses around its argument; write sin(...)"],
            "sin x y": ["sin needs parentheses around its argument; write sin(...)"],
            "sin x(x+1)": ["sin needs parentheses around its argument; write sin(...)"],
            "2 sin x cos x": ["sin needs parentheses; write sin(x)", "cos needs parentheses; write cos(x)"],
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(self._reasons(text), expected)
                self.assertTrue(all(m.bare for m in misspellings(text, self.UNARY, self.GLUED, self.FUNCTIONS)))

    def test_glued_names(self) -> None:
        cases = {
            "sinx": ("sinx is read as one variable; write sin(x)", ("x",), False),
            "sin2x/2": ("sin2x is read as one variable; write sin(2x)", ("x",), False),
            "xlnx - x": ("xlnx is read as one variable; write x*ln(x)", ("x",), False),
            "asinhx": ("asinhx is read as one variable; write asinh(x)", ("x",), False),
            "cost": ("cost is read as one variable; write cos(t)", ("t",), False),
            "xe^x": ("xe is read as one variable; write x*e^x", ("x",), True),
            "Ae^(kt)": ("Ae is read as one variable; write A*e^(kt)", ("A",), True),
            "xpi": ("xpi is read as one variable; write x*pi", ("x",), False),
            "pix": ("pix is read as one variable; write pi*x", ("x",), False),
            "log2x": ("log2x is read as one variable; write log2(x) or log(2x)", ("x",), False),
            "ln2x": ("ln2x is read as one variable; write ln(2)*x or ln(2x)", ("x",), False),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                found = misspellings(text, self.UNARY, self.GLUED, self.FUNCTIONS)
                self.assertEqual([(m.reason, m.letters, m.powered, m.bare) for m in found], [expected + (False,)])

    def test_standard_syntax_has_none(self) -> None:
        for text in (
            "sin(x)",
            "sin (x)",
            "sin^2(x) + cos^2(x)",
            "ln|x|",
            "x*ln(x)",
            "x*e^x",
            "e^x",
            "exp(x)",
            "2x*sin(x)",
            "pi*r^2",
            "sech(x)",
            "re(x)",
            "ex(2)",
            "A.x + 1",
            "cos_theta^2",
            "log2(x)",
            "x0 + xmax",
        ):
            with self.subTest(text=text):
                self.assertEqual(self._reasons(text), [])

    def test_names_that_start_with_a_function_name(self) -> None:
        hint = "write it in standard syntax (e.g. sqrt(2), sin(x)*e^x) or rename it"
        cases = {
            "sqrt2/2": ["sqrt2 is read as one variable; write sqrt(2)"],
            "e^(x*ln2)": ["ln2 is read as one variable; write ln(2)"],
            "sin2": ["sin2 is read as one variable; write sin(2)"],
            "sinxe^x": [f"sinxe is read as one variable; {hint}"],
            "sinpix": [f"sinpix is read as one variable; {hint}"],
            "sinx2": [f"sinx2 is read as one variable; {hint}"],
            # descriptive names too: check_steps and solve decide what they mean
            "costs - revenue": [f"costs is read as one variable; {hint}", f"revenue is read as one variable; {hint}"],
            "seconds*1000": [f"seconds is read as one variable; {hint}"],
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(self._reasons(text), expected)

    def test_decomposes(self) -> None:
        keys = ("sin", "cos", "ln", "e", "pi")
        for name in ("sinxe", "sinxcosx", "exe", "sin2", "sinpix"):
            with self.subTest(name=name):
                self.assertTrue(decomposes(name, keys + ("x",), keys))
        for name in ("costs", "x0", "xx", "revenue", "sin", "pex"):
            with self.subTest(name=name):
                self.assertFalse(decomposes(name, keys + ("x",), keys))

    def test_kept_names(self) -> None:
        self.assertEqual(self._reasons("cost < 1", keep=("cost",)), [])
        self.assertEqual(self._reasons("ex = 1", keep=("ex",)), [])

    def test_glued_calls(self) -> None:
        glued = ("sin", "asin", "ln", "log", "cos")
        self.assertEqual(glued_call("sinx", glued), ("", "sin", "x"))
        self.assertEqual(glued_call("asinx", glued), ("", "asin", "x"))
        self.assertEqual(glued_call("sin2x", glued), ("", "sin", "2x"))
        self.assertEqual(glued_call("xlnx", glued), ("x", "ln", "x"))
        for name in ("costs", "cos_t", "xycosx", "sin", "seconds", "logs2", "log2x", "log10x", "ln2x"):
            with self.subTest(name=name):
                self.assertIsNone(glued_call(name, glued))
        # a function name is never taken for a glued call: sech is not sec(h)
        functions = ("sech", "csch", "coth", "sinc")
        for name in functions:
            with self.subTest(name=name):
                self.assertIsNone(glued_call(name, ("sec", "csc", "cot", "sin"), functions))
        self.assertEqual(glued_call("sinhx", ("sin", "sinh")), ("", "sinh", "x"))
        # the letter before is never the start of a function name: asinhx is not a*sinh(x)
        self.assertIsNone(glued_call("asinhx", ("sinh",), ("asinh",)))
        self.assertEqual(glued_call("asinhx", ("sinh", "asinh"), ("asinh",)), ("", "asinh", "x"))
        self.assertEqual(glued_call("xasinhx", ("sinh", "asinh"), ("asinh",)), ("x", "asinh", "x"))


class TestAmbiguousDivision(unittest.TestCase):
    FUNCTIONS = ("sin", "cos", "tan", "cosh", "sqrt", "log", "exp")

    def test_a_factor_after_the_divisor(self) -> None:
        for text, divisor in (
            ("(3x+5)/(x+1)(x+2)", "(x+1)"),
            ("1/x(x+1)", "x"),
            ("1/(1-x)(1+x)", "(1-x)"),
            ("x/(x-1)^2(x+1)", "(x-1)^2"),
            ("1/x^2(x+1)", "x^2"),
            ("sin(2*x)/2x", "2"),
            ("x/2e^x", "2"),
            ("1/2x", "2"),
            ("1/(x+1) (x+2)", "(x+1)"),
            ("1/sin(x)cos(x)", "sin(x)"),
            ("1/(x+1)^-2(x+2)", "(x+1)^-2"),
            ("1/(x+1)²(x+2)", "(x+1)²"),
            ("1/x²(x+1)", "x²"),
            ("1/cos^2(x)sin(x)", "cos^2(x)"),
            ("1/sin²(x)(x+1)", "sin²(x)"),
            ("1/√(x+1)(x+2)", "√(x+1)"),
            ("1/√x(x+1)", "√x"),
            ("1/2√x", "2"),
            ("1/x√x", "x"),
            ("1/(x+1)√x", "(x+1)"),
            ("1/πx", "π"),
            ("1/2πx", "2"),
        ):
            with self.subTest(text=text):
                self.assertEqual(ambiguous_division(text, self.FUNCTIONS), divisor)

    def test_clear_divisions(self) -> None:
        for text in (
            "(3x+5)/((x+1)(x+2))",
            "(1/(x+1))*(x+2)",
            "1/(x+1) + 1/(x+2)",
            "sin(x)/x",
            "e^x/x^2",
            "1/sqrt(x+1)",
            "1/2*x",
            "x/(2*e^x)",
            "(x^2+1)/(x-1)",
            "2/(x^2-1)",
            "1/(x+1)^2",
            "x/2 - 1",
            "1/x",
            "1/cos^2(x)",
            "x/sin^2(x)",
            "1/cosh^2(x) + 1",
            "1/tan^3(x)",
            "1/sin²(x)",
            "1/(x-1)²",
            "x/(1+x)² + 1",
            "e^x/(1+x)³",
            "1/x⁻¹",
            "1/(x+1)^(2)",
            "1/arctan(x)",
            "x/1e3",
            "x/2.5e-3 + 1",
            "1/√(x+1)",
            "1/π + x",
            "x/(2√x)",
        ):
            with self.subTest(text=text):
                self.assertIsNone(ambiguous_division(text, self.FUNCTIONS))


class TestSumCall(unittest.TestCase):
    """cas_text.sum_call: the one sum simplify reads, and the other ways of writing one it refuses."""

    def test_sums(self) -> None:
        for text, parts in (
            ("summation(k^2, k, 1, n)", ("k^2", "k", "1", "n")),
            ("  summation (k^2,k,1,n) ", ("k^2", "k", "1", "n")),
            ("summation('k^2', 'k', 1, n)", ("k^2", "k", "1", "n")),
            ('summation("1/k^2", "k", 1, Infinity)', ("1/k^2", "k", "1", "Infinity")),
            ("sum(k^2, k, 1, n)", ("k^2", "k", "1", "n")),
            ("sum(f(k, 2), k, 0, 2n)", ("f(k, 2)", "k", "0", "2n")),
            ("summation(max(k, 2), k, 1, 5)", ("max(k, 2)", "k", "1", "5")),
        ):
            with self.subTest(text=text):
                self.assertEqual(sum_call(text), parts)

    def test_not_sums(self) -> None:
        for text in (
            "x^2+1",
            "sum([1, 2, 3])",
            "sum(1, 2)",
            "sum(a, 2, 3, 4)",
            "summations",
            "x*summand",
            "total_sum_2 + 1",
        ):
            with self.subTest(text=text):
                self.assertIsNone(sum_call(text))

    def test_refusals(self) -> None:
        for text, reason in (
            ("2*summation(k, k, 1, n)", "part of a larger expression"),
            ("summation(k, k, 1, n)^2", "part of a larger expression"),
            ("summation(k, k, 1, n) + summation(k^2, k, 1, n)", "one sum at a time"),
            ("summation(summation(j, j, 1, k), k, 1, n)", "one sum at a time"),
            ("Sum(k^2, (k, 1, n))", "Sum(...) is not read"),
            ("Sum(k^2, k, 1, n)", "Sum(...) is not read"),
            ("summation(k^2, (k, 1, n))", "summation(term, (k, a, b))"),
            ("sum(k^2, (k, 1, n))", "sum(term, (k, a, b))"),
            ("summation(k^2, k=1..n)", "four arguments"),
            ("summation(k^2, k, 1)", "four arguments"),
            ("summation(k^2, k, , n)", "four arguments"),
            ("∑(k^2, k, 1, n)", "∑"),
            ("Σ(k^2, k, 1, n)", "Σ"),
            ("Σ_(k=1)^n k^2", "Σ"),
            ("Σk^2", "Σ"),
            ("\\sum_{k=1}^{n} k^2", "sum notation with limits"),
            ("sum_{k=1}^{\\infty} 1/k^2", "sum notation with limits"),
            ("\\prod_{k=1}^n k", "sum notation with limits"),
        ):
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as raised:
                    sum_call(text)
                self.assertIn(reason, str(raised.exception))
                self.assertIn("summation(term, k, a, b)", str(raised.exception))

    def test_replace_name(self) -> None:
        self.assertEqual(replace_name("i^2 + 2i - sin(i)", "i", "k"), "k^2 + 2k - sin(k)")
        self.assertEqual(replace_name("e^(-e) + 1e5 + exp(e)", "e", "m"), "m^(-m) + 1e5 + exp(m)")
        self.assertEqual(replace_name("pi*k + pix", "pi", "m"), "m*k + pix")
        self.assertEqual(names_in("x1*θ + 2e3 - k_2"), ["x1", "θ", "k_2"])

    def test_glued_index(self) -> None:
        self.assertEqual(glued_index("kx^k", "k"), ("kx", "k*x"))
        self.assertEqual(glued_index("2xk + 1", "k"), ("xk", "x*k"))
        self.assertEqual(glued_index("a*r^n", "n"), None)
        for text in ("k*x^k", "k2 + k_max", "sin(k)", "kf(k)", "factorial(k)", "x.k"):
            with self.subTest(text=text):
                self.assertIsNone(glued_index(text, "k"))
        self.assertIsNone(glued_index("pi*p^2", "p", ("pi",)))
        self.assertEqual(glued_index("pi*p^2", "p"), ("pi", "p*i"))

    def test_glued_factorial(self) -> None:
        self.assertEqual(glued_factorial("x^k/2k!"), ("2k!", "write 2*k! or (2k)!"))
        self.assertEqual(glued_factorial("1/0.5k!"), ("0.5k!", "write 0.5*k! or (0.5k)!"))
        # 3 n! is 3*n! to both readers
        for text in ("1/k!", "x^k/(2k)!", "2*k!", "3!", "k != 2", "1/(3 n!)"):
            with self.subTest(text=text):
                self.assertIsNone(glued_factorial(text))


class TestCasTextHelpers(unittest.TestCase):
    def test_has_inequality(self) -> None:
        for text in ("x < 2", "x>=1", "x != 3", "x ≤ 2", "x ≠ 1"):
            self.assertTrue(has_inequality(text), text)
        self.assertFalse(has_inequality("x^2 = 4"))

    def test_find_closing_parenthesis(self) -> None:
        self.assertEqual(find_closing_parenthesis("f(a(b)c)d", 1), 7)
        self.assertEqual(find_closing_parenthesis("f(a", 1), -1)

    def test_split_top_level_commas(self) -> None:
        self.assertEqual(split_top_level_commas("a, f(b, c), [d, e]"), ["a", "f(b, c)", "[d, e]"])


def _sorted_roots(roots: Sequence[complex]) -> List[complex]:
    return sorted(roots, key=lambda z: (round(z.real, 6), round(z.imag, 6)))


class TestPolynomialRoots(unittest.TestCase):
    def assert_roots(self, coefficients: Sequence[float], expected: Sequence[complex], tolerance: float = 1e-9) -> None:
        roots = _sorted_roots(polynomial_roots(coefficients))
        wanted = _sorted_roots(expected)
        self.assertEqual(len(roots), len(wanted), roots)
        for root, value in zip(roots, wanted):
            self.assertLess(abs(root - value), tolerance, (roots, wanted))

    def test_quadratic(self) -> None:
        self.assert_roots([6, -5, 1], [2, 3])

    def test_complex_pair(self) -> None:
        self.assert_roots([1, 0, 1], [1j, -1j])

    def test_cubic_with_three_real_roots(self) -> None:
        # x^3 - 3x + 1 (roots 2cos(2pi/9), 2cos(4pi/9), 2cos(8pi/9)): three real roots
        expected = [2 * math.cos(2 * math.pi * k / 9) for k in (1, 2, 4)]
        self.assert_roots([1, -3, 0, 1], expected)
        for root in polynomial_roots([1, -3, 0, 1]):
            self.assertEqual(root.imag, 0.0)

    def test_real_roots_are_exactly_real(self) -> None:
        roots = polynomial_roots([1, 1, 0, 1])  # x^3 + x + 1
        real = [root for root in roots if root.imag == 0.0]
        self.assertEqual(len(real), 1)
        self.assertLess(abs(real[0].real - (-0.6823278038280193)), 1e-12)

    def test_multiple_root(self) -> None:
        # (x - 2)^5
        coefficients = [-32, 80, -80, 40, -10, 1]
        self.assert_roots(coefficients, [2] * 5, tolerance=1e-12)

    def test_zero_roots(self) -> None:
        self.assert_roots([0, 0, -1, 1], [0, 0, 1])

    def test_trailing_zero_coefficients_and_constants(self) -> None:
        self.assert_roots([-1, 1, 0, 0], [1])
        self.assertEqual(polynomial_roots([5]), [])

    def test_shifted_powers_are_solved_directly(self) -> None:
        for scale, shift, degree, rest in ((1000, -1, 20, -5000), (2, 0.5, 7, 5), (1, 0, 15, -3), (1, 3, 6, 4)):
            coefficients = [scale * math.comb(degree, k) * (-shift) ** (degree - k) for k in range(degree + 1)]
            coefficients[0] += rest
            roots = polynomial_roots(coefficients)
            self.assertEqual(len(roots), degree)
            for root in roots:
                self.assertAlmostEqual(abs(scale * (root - shift) ** degree + rest) / abs(rest), 0, places=9)
            real = [root for root in roots if root.imag == 0]
            self.assertEqual(len(real), 1 if degree % 2 else 2 if rest < 0 else 0)
        self.assertEqual(polynomial_roots([math.comb(20, k) * (-1) ** k for k in range(21)]), [1 + 0j] * 20)

    def test_a_constant_has_no_roots(self) -> None:
        self.assertEqual(polynomial_roots([]), [])

    def test_cube_roots_of_two(self) -> None:
        expected = [2 ** (1 / 3) * cmath.exp(2j * math.pi * k / 3) for k in range(3)]
        self.assert_roots([-2, 0, 0, 1], expected)


class TestAdaptiveIntegral(unittest.TestCase):
    def test_polynomial(self) -> None:
        estimate = adaptive_integral(lambda x: x * x, 0.0, 3.0)
        assert estimate is not None
        self.assertTrue(estimate["converged"])
        self.assertAlmostEqual(estimate["value"], 9.0, places=12)

    def test_oscillating_integrand(self) -> None:
        estimate = adaptive_integral(lambda x: math.sin(x * x), 0.0, 3.0)
        assert estimate is not None
        self.assertAlmostEqual(estimate["value"], 0.773562526893769, places=12)

    def test_integrable_endpoint_singularity(self) -> None:
        estimate = adaptive_integral(lambda x: 1 / math.sqrt(x), 0.0, 1.0)
        assert estimate is not None
        self.assertAlmostEqual(estimate["value"], 2.0, places=6)

    def test_semicircle(self) -> None:
        estimate = adaptive_integral(lambda x: math.sqrt(max(0.0, 1 - x * x)), -1.0, 1.0)
        assert estimate is not None
        self.assertAlmostEqual(estimate["value"], math.pi / 2, places=8)

    def test_divergent_integral_does_not_converge(self) -> None:
        estimate = adaptive_integral(lambda x: 1 / x, 0.0, 1.0)
        assert estimate is not None
        self.assertFalse(estimate["converged"])

    def test_undefined_integrand(self) -> None:
        def undefined_above_one(x: float) -> Optional[float]:
            return None if x > 1 else x

        self.assertIsNone(adaptive_integral(undefined_above_one, 0.0, 2.0))

    def test_empty_interval(self) -> None:
        self.assertEqual(adaptive_integral(lambda x: x, 1.0, 1.0), {"value": 0.0, "error": 0.0, "converged": True})


class TestFormatting(unittest.TestCase):
    def test_snap(self) -> None:
        self.assertEqual(snap(2.0000000000000004), 2.0)
        self.assertEqual(str(snap(-0.0)), "0.0")
        self.assertEqual(snap(0.5), 0.5)

    def test_format_number(self) -> None:
        self.assertEqual(format_number(3.0), "3")
        self.assertEqual(format_number(-0.6823278038280193), "-0.682327803828019")

    def test_format_complex(self) -> None:
        self.assertEqual(format_complex(complex(0.5, 1.25)), "0.5+1.25*i")
        self.assertEqual(format_complex(complex(-0.5, -1)), "-0.5-i")
        self.assertEqual(format_complex(complex(0, 2)), "2*i")
        self.assertEqual(format_complex(complex(0, -1)), "-i")
        self.assertEqual(format_complex(complex(4, 0)), "4")

    def test_distinct_values(self) -> None:
        self.assertEqual(distinct_values([2.0, 1.0, 2.0 + 1e-12, 1.0]), [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
