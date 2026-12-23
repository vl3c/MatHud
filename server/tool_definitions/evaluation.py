"""Tools that evaluate expressions and convert units."""

from __future__ import annotations

from typing import Any, Dict, List

EVALUATION_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "evaluate_expression",
            "description": "Calculate or evaluate a mathematical expression and return its decimal value (for an exact fraction or radical, use simplify). Use for arithmetic (+, -, *, /, ^, and % for the remainder: 17 % 5 = 2; % never means percent), algebra, complex numbers (3 + 4i) and math functions. Supports variables (x, y), constants (e, pi, i), and functions: sin, cos, tan, sqrt, cbrt, nthroot (real n-th root, so nthroot(-8, 3) = -2), log (base 10, as on calculators; log(x, b) has base b), ln (the natural logarithm), log10, log2, factorial, arrangements, permutations, combinations, asin, acos, atan, atan2 (atan2(y, x) is the angle of the point (x, y), between -pi and pi), sec, csc, cot, asec, acsc, acot, sinh, cosh, tanh, asinh, acosh, atanh, exp, abs, sign, pow, mod (remainder with the sign of the divisor, like %, so mod(-7, 3) = 2), gamma, erf, re, im, arg (angle of a complex number, between -pi and pi), conj, det, bin, round, ceil, floor, trunc, max, min, sum, gcd, lcm, is_prime, prime_factors, mod_pow, mod_inverse, next_prime (smallest prime >= n, so next_prime(7) = 7), prev_prime (largest prime <= n), totient, divisors, mean, median, mode, stdev, variance (of a sample, dividing by n - 1), pstdev, pvariance (of a population, dividing by n), random, randint. Also supports sequence/series helpers such as summation('n^2','n',0,50), product('n+1','n',0,10), arithmetic_sum(1,2,20), geometric_sum(3,0.5,15), geometric_sum_infinite(3,0.5), ratio_test('1/factorial(n)','n'), root_test('(1/2)^n','n'), and p_series_test(2). Numbers like 2e-3 are scientific notation (0.002); write 2*e for a multiple of Euler's number.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression to be evaluated. Example: '5*x - 1' or 'sin(x)'. A plotted function, piecewise ones included, is read by name, as f(3) or 2*f(x) + g(1), and a point's coordinates as A.x and A.y: '3*A.x + 10', 'f(A.x)', 'sqrt((A.x-B.x)^2 + (A.y-B.y)^2)'.",
                    },
                    "variables": {
                        "type": ["object", "null"],
                        "description": "Dictionary containing key-value pairs of the variables and values to be substituted in the expression. Example: {'x': 2, 'y': 3}",
                    },
                },
                "required": ["expression", "variables"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_linear_algebra_expression",
            "description": "Evaluates matrix/vector/scalar expressions (linear algebra). Use for determinant, inverse, transpose, matrix multiplication, and eigen computations with named objects. Decompositions: eigs(A) returns {values, eigenvectors}, lup(A) returns {L, U, p} with P*A = L*U, where p[j] is the row of P that holds the 1 of column j (row i of A is row p[i] of L*U), qr(A) returns {Q, R}. rref(A) returns the reduced row echelon form (pivots below a 1e-10 relative tolerance count as zero; rref(A, tol) sets an absolute tolerance) and rank(A) the matrix rank.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "objects": {
                        "type": "array",
                        "minItems": 1,
                        "description": "List of named linear algebra objects available to the expression evaluator.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {
                                    "type": "string",
                                    "description": "Identifier used to reference the object inside the expression. Must start with a letter or underscore.",
                                },
                                "value": {
                                    "description": "Scalar, vector, or matrix definition for the object.",
                                    "anyOf": [
                                        {"type": "number"},
                                        {"type": "array", "minItems": 1, "items": {"type": "number"}},
                                        {
                                            "type": "array",
                                            "minItems": 1,
                                            "items": {"type": "array", "minItems": 1, "items": {"type": "number"}},
                                        },
                                    ],
                                },
                            },
                            "required": ["name", "value"],
                            "additionalProperties": False,
                        },
                    },
                    "expression": {
                        "type": "string",
                        "description": "Math.js compatible expression composed of the provided object names and supported linear algebra functions. Example: 'A + B', 'inv(A) * b', 'rref(A)' or 'qr(A)'.",
                    },
                },
                "required": ["objects", "expression"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert",
            "description": "Converts a numeric value between units (e.g., degrees to radians, km to m, Fahrenheit to Celsius), given as math.js unit names: deg, rad, km, m, mile/hour, kcal, degF, degC. For Cartesian/polar coordinate conversion, use convert_coordinates instead.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "The value to be converted"},
                    "from_unit": {
                        "type": "string",
                        "description": "The unit to convert from, as a math.js unit name (e.g. 'degF', 'km', 'deg')",
                    },
                    "to_unit": {
                        "type": "string",
                        "description": "The unit to convert to, as a math.js unit name (e.g. 'degC', 'm', 'rad')",
                    },
                },
                "required": ["value", "from_unit", "to_unit"],
                "additionalProperties": False,
            },
        },
    },
]
