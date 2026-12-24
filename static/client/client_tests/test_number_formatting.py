"""Number formatting by the Brython runtime itself.

Brython 3.15.1 formats some numbers wrongly without any error: ``f"{1.9999:.2f}"`` gives
"1.10". These tests fail on such a release before it is adopted.
"""

from __future__ import annotations

import unittest


class TestNumberFormatting(unittest.TestCase):
    def test_rounding_carries_into_the_digits_before(self) -> None:
        for value, spec, expected in (
            (1.9999, ".2f", "2.00"),
            (2.99999, ".2f", "3.00"),
            (1.99999999999, ".9f", "2.000000000"),
            (9.9996, ".3f", "10.000"),
            (-0.9999, ".1f", "-1.0"),
            (199.996, ".2f", "200.00"),
        ):
            with self.subTest(value=value, spec=spec):
                self.assertEqual(format(value, spec), expected)

    def test_every_format_reads_back_near_its_number(self) -> None:
        for digits in range(1, 10):
            for step in range(1, 200):
                value = step - 10.0 ** -(digits + 2)
                with self.subTest(value=value, digits=digits):
                    text = f"{value:.{digits}f}"
                    self.assertLessEqual(abs(float(text) - value), 0.51 * 10.0**-digits)

    def test_general_format(self) -> None:
        for value, spec, expected in (
            (1234.5678, ".6g", "1234.57"),
            (0.000012345, ".3g", "1.23e-05"),
            (1e21, ".3g", "1e+21"),
            (2.0, "g", "2"),
        ):
            with self.subTest(value=value, spec=spec):
                self.assertEqual(format(value, spec), expected)
