"""Tools that simplify, expand, factor and solve, check steps and give Taylor polynomials."""

from __future__ import annotations

from typing import Any, Dict, List

ALGEBRA_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "simplify",
            "description": "Simplifies a mathematical expression. Numbers stay exact, so it also gives exact answers to arithmetic: '1/3 + 1/4' gives 7/12, 'sqrt(12)' gives 2*sqrt(3) and '0.1 + 0.2' gives 3/10. Use it when the user wants an exact fraction or radical rather than a decimal. For the closed form of a sum or series, give the sum alone as summation(term, k, a, b): 'summation(k^2, k, 1, n)' gives n*(n+1)*(2*n+1)/6, 'summation(1/k^2, k, 1, Infinity)' gives pi^2/6 and 'summation(r^k, k, 0, Infinity)' gives 1/(1-r) for -1 < r < 1; a divergent series is reported as such. The bounds are whole numbers, a symbol such as n (or 2n, n-1), or Infinity for the upper one. Write products with * (k*x, not kx) and factorials as k! or factorial(k).",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression represented as a string. Example: 'x^2 + 2*x + 1'. A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "expand",
            "description": "Expands a mathematical expression. Give variable to split a ratio of polynomials in that variable into partial fractions over the rationals, as calculators' expand(expr, x) does: 2/(x^2-1) gives 1/(x-1) - 1/(x+1), an improper fraction also gives its polynomial part ((x^2+1)/(x-1) gives x + 1 + 2/(x-1)), and a quadratic with no rational roots such as x^2+1 stays whole. Put a product in a denominator in parentheses, as in (3x+5)/((x+1)(x+2)); (3x+5)/(x+1)(x+2) is refused as ambiguous. Leave variable null for ordinary expansion.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression represented as a string. Examples: '(x+1)^2', '2/(x^2-1)', '(3x+5)/((x+1)(x+2))'. Standard syntax: call every function with parentheses (sin(x), ln(x), log(x) for base 10) and write products with * or a number before a letter (2x, x*e^x). A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                    },
                    "variable": {
                        "type": ["string", "null"],
                        "description": "The variable of a rational function to split into partial fractions, e.g. 'x'; null for ordinary expansion.",
                    },
                },
                "required": ["expression", "variable"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "factor",
            "description": "Factors a mathematical expression.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression represented as a string. Example: 'x^2 - 1'. A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "solve",
            "description": "Solves an equation, or an inequality in one variable, for a variable. Equations give the list of roots. Inequalities (<, <=, >, >=, also chained such as 1 < 2x+1 <= 5) give the solution set as inequalities and in interval notation, e.g. '2 < x < 3; interval notation: (2, 3)'. interval restricts the roots, or an inequality's answer, to an interval such as '[0, 2*pi]' (brackets are honoured: '[0, 2*pi)' leaves out 2*pi); leave it null unless the user names one. Without one, a periodic equation or inequality is answered on [-2*pi, 2*pi].",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "equation": {
                        "type": "string",
                        "description": "The equation or inequality as a string. Examples: 'x^2 - 1 = 0', 'x^2 - 5x + 6 < 0', '|x - 1| >= 2', '(x-1)/(x+2) > 0'. Standard syntax only: call every function with parentheses (sin(x), ln(x), log(x) for base 10), write products with * or a number before a letter (2x, x*e^x), use e^x or exp(x), and |x| or abs(x); other spellings are refused with a hint. A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                    },
                    "variable": {"type": "string", "description": "The variable to solve for. Example: 'x'"},
                    "interval": {
                        "type": ["string", "null"],
                        "description": "Optional interval for the roots or the inequality's answer, e.g. '[0, 2*pi]' or '[0, 2*pi)'; null unless the user names one.",
                    },
                },
                "required": ["equation", "variable", "interval"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "solve_system_of_equations",
            "description": "Solves a system of mathematical equations. Returns either plain text such as 'x = 1, y = 2' (or 'x1 = .., y1 = .., x2 = .., y2 = ..' for several solutions) or, when it falls back to the numeric solver, the solve_numeric JSON object whose 'solutions' list holds one {variable: value} entry per solution.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "equations": {
                        "type": "array",
                        "description": "An array of mathematical equations represented as strings. Example: ['2*x/3 = y', 'x-2 = y']. A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                        "items": {"type": "string"},
                    }
                },
                "required": ["equations"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "solve_numeric",
            "description": "Numerically solves a system of equations using multi-start Newton-Raphson. Use for transcendental, mixed nonlinear, or systems that can't be solved symbolically (e.g., sin(x) + y = 1, x^2 + y^2 = 4). Supports any number of variables. Returns multiple solutions when they exist.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "equations": {
                        "type": "array",
                        "description": "Array of equation strings. Use '=' for equations (e.g., ['sin(x) + y = 1', 'x^2 + y^2 = 4']). If no '=' is present, the expression is assumed equal to 0. Variables are auto-detected. A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                        "items": {"type": "string"},
                    }
                },
                "required": ["equations"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_steps",
            "description": (
                "Checks a derivation: given the steps of a worked solution in order, says for each step whether it "
                "is equivalent to the previous one and names the first wrong step with a reason and a point where the "
                "two differ. Steps are all expressions, each a rewrite of the one before (['(x+1)^2 - 1', "
                "'x^2 + 2x', 'x(x+2)']), or all equations and inequalities (['x^2 = 4x', 'x = 4'], ['-2x > 6', "
                "'x < -3']), or a rearranged formula (['v = u + a*t', 't = (v - u)/a']). Equations are compared by "
                "the values of the unknown they hold for, a formula at sample values of its other letters, so it "
                "catches a solution lost by dividing, one gained by squaring and never checked, and an inequality "
                "not turned. Verdicts: equivalent, not_equivalent, undecided (the reason says how to settle it), "
                "loses_solutions, gains_solutions (allowed if a later step drops the extra one). Also returns "
                "the set step 1 holds for (one unknown). 2 to 12 steps. Use it to check a user's working, or your own multi-step "
                "algebra before presenting it."
            ),
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "minItems": 2,
                        "description": (
                            "The steps in order, one per entry, all expressions or all equations and inequalities. "
                            "Write a chain a = b = c of expressions as the separate steps a, b, c. Equations: one "
                            "equation or inequality per step, with several solutions as 'x = 2 or x = 3' or "
                            "'x = 1 ± sqrt(2)', a range as '-1 < x <= 2', conditions together as 'x > 0 and x < 5', "
                            "a rounded value as 'x ≈ 1.41', and an empty or full set as 'no solution' or 'all real "
                            "numbers'; no commas, no side computations such as the discriminant, and no systems of equations. "
                            "Formulas: write a*t, not at. Example: "
                            "['sqrt(x+2) = x', 'x + 2 = x^2', 'x = 2 or x = -1', 'x = 2']. Standard syntax only: call "
                            "every function with parentheses (sin(x), ln(x), log(x) for base 10), write products with * or a "
                            "number before a letter (2x, x*e^x), use e^x or exp(x), and |x| or abs(x); other "
                            "spellings are refused with a hint. Angles are in radians (30° is allowed). A plotted "
                            "function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y."
                        ),
                        "items": {"type": "string"},
                    },
                    "given": {
                        "type": ["array", "null"],
                        "description": (
                            "For equations and inequalities: what holds in the whole derivation. Conditions on the "
                            "unknown or the other letters ('x > 0' for a length, '0 <= x <= 2*pi' for the interval of "
                            "a trig equation, 'r > 0' for r = sqrt(A/pi)), and the values that a step puts in for "
                            "letters or a substitution ('b = 6', 'u = x^2'). Example: "
                            "['0 <= x <= 2*pi']. null when nothing is given, and for expressions."
                        ),
                        "items": {"type": "string"},
                    },
                },
                "required": ["steps", "given"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "taylor_polynomial",
            "description": "Taylor polynomial of a function at a point up to a given order (a Maclaurin polynomial at 0), from the server's SymPy engine. Returns the polynomial in powers of (x - a), ready for draw_function (e.g. 'x - x^3/6 + x^5/120' for sin(x) at 0, order 5), the first omitted term (next_term) and a remainder_note on the size of the error. Refused where the function is not smooth at the point (abs(x), sqrt(x), 1/x or ln(x) at 0). Orders 0 to 10.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The function as an expression in the variable. Examples: 'e^x', 'sin(x)', 'ln(1+x)', '1/(1-x)'. Standard syntax only: call every function with parentheses (sin(x), ln(x), log(x) for base 10), write products with * or a number before a letter (2x, x*e^x), use e^x or exp(x), and |x| or abs(x), and put a product in a denominator in parentheses (1/((1-x)(1+x)), as 1/(1-x)(1+x) is ambiguous); other spellings are refused with a hint. A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                    },
                    "variable": {"type": "string", "description": "The function's variable. Example: 'x'"},
                    "point": {
                        "type": "string",
                        "description": "The centre a: a real number or exact value such as '0', '1', '-2', '1/2' or 'pi/4'.",
                    },
                    "order": {"type": "integer", "description": "The highest power of (x - a), 0 to 10."},
                },
                "required": ["expression", "variable", "point", "order"],
                "additionalProperties": False,
            },
        },
    },
]
