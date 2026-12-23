"""The implementations that rows of ``expression_functions.FUNCTIONS`` name as text.

They need the browser (math.js, SymPy through the server) or modules that do, so
``expression_functions`` imports this module on first use only.
"""

from __future__ import annotations

from utils.algebra.integer_functions import (  # noqa: F401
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
from utils.calculus.series import (  # noqa: F401
    arithmetic_sum,
    geometric_sum,
    geometric_sum_infinite,
    p_series_test,
    product,
    ratio_test,
    root_test,
    summation,
)
from utils.math_utils import MathUtils
from utils.statistics.list_statistics import mean, median, mode, pstdev, pvariance, stdev, variance  # noqa: F401

sqrt = MathUtils.sqrt
pow = MathUtils.pow
det = MathUtils.det
random = MathUtils.random
round = MathUtils.round
limit = MathUtils.limit
derivative = MathUtils.derivative
integral = MathUtils.integral
simplify = MathUtils.simplify
expand = MathUtils.expand
factor = MathUtils.factor
solve = MathUtils.solve
