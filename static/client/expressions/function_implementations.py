"""The implementations that rows of ``expression_functions.FUNCTIONS`` name as text.

Most of them need the browser (math.js, or SymPy through the server), so
``expression_functions`` imports this module on first use only.
"""

# ruff: noqa: F401
from __future__ import annotations

from expressions.mathjs_functions import det, pow, random, round, sqrt
from utils.algebra.integer_functions import (
    arrangements,
    combinations,
    divisors,
    gcd,
    is_prime,
    lcm,
    mod_inverse,
    mod_pow,
    next_prime,
    permutations,
    prev_prime,
    prime_factors,
    totient,
)
from utils.calculus.derivatives import derivative
from utils.calculus.integrals import integral
from utils.calculus.limits import limit
from utils.calculus.series import (
    arithmetic_sum,
    geometric_sum,
    geometric_sum_infinite,
    p_series_test,
    product,
    ratio_test,
    root_test,
    summation,
)
from utils.cas.equations import solve
from utils.cas.rewrites import expand, factor, simplify
from utils.statistics.list_statistics import mean, median, mode, pstdev, pvariance, stdev, variance
