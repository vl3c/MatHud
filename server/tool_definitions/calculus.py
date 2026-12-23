"""Tools for limits, derivatives, integrals and arc length."""

from __future__ import annotations

from typing import Any, Dict, List

CALCULUS_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "limit",
            "description": "Computes the limit of a function as it approaches a value. If the symbolic limit does not finish (e.g. abs(x)/x), returns an error with a numeric estimate where one is clear",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression represented as a string. Example: 'ln(x)^2' (ln is the natural logarithm, log is base 10). A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                    },
                    "variable": {
                        "type": "string",
                        "description": "The variable with respect to which the limit is computed.",
                    },
                    "value_to_approach": {"type": "string", "description": "The value the variable approaches."},
                },
                "required": ["expression", "variable", "value_to_approach"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "derive",
            "description": "Computes the derivative of a function with respect to a variable",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression represented as a string. Example: '2*x + 3'. A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                    },
                    "variable": {
                        "type": "string",
                        "description": "The variable with respect to which the derivative is computed.",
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
            "name": "integrate",
            "description": "Computes the integral of a function with respect to a variable. Specify the lower and upper bounds only for definite integrals.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression represented as a string. Example: '2*x + 3'. A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                    },
                    "variable": {
                        "type": "string",
                        "description": "The variable with respect to which the integral is computed. Example: 'x'",
                    },
                    "lower_bound": {
                        "type": ["number", "string", "null"],
                        "description": "The lower bound of the integral: a number, or text for an exact value, e.g. 'pi/2', 'sqrt(2)', '1/3' or '-Infinity'.",
                    },
                    "upper_bound": {
                        "type": ["number", "string", "null"],
                        "description": "The upper bound of the integral, a number or text like lower_bound, e.g. 'pi' or 'Infinity'.",
                    },
                },
                "required": ["expression", "variable", "lower_bound", "upper_bound"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "numeric_integrate",
            "description": "Numerically approximate a definite integral over finite bounds using trapezoid, midpoint, or Simpson's rule. Returns value, error_estimate and steps. Equal bounds give 0; reversed bounds give the negated value. An integrand that is singular or undefined inside the interval (1/x across 0, tan(x) across pi/2) is an error, since the integral is improper and may diverge: integrate each side separately. Where the integrand is undefined at a bound (ln(x) at 0), the midpoint rule is used and the result carries a warning that the value is approximate.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Integrand expression such as 'sin(x)' or 'x^2 + 1'. A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                    },
                    "variable": {"type": "string", "description": "Integration variable, typically 'x'."},
                    "lower_bound": {"type": "number", "description": "Lower finite bound of integration."},
                    "upper_bound": {"type": "number", "description": "Upper finite bound of integration."},
                    "method": {
                        "type": ["string", "null"],
                        "enum": ["trapezoid", "midpoint", "simpson", None],
                        "description": "Numeric integration method. Null defaults to 'simpson'.",
                    },
                    "steps": {
                        "type": ["integer", "null"],
                        "description": "Number of subintervals. Must be a positive integer and <= 10000. Null defaults to 200.",
                    },
                },
                "required": ["expression", "variable", "lower_bound", "upper_bound", "method", "steps"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "arc_length",
            "description": "Measures the length of a curve between two parameter values (arc length), numerically, with an error estimate, like a graphing calculator's arc( command: a function y = f(x) from x = a to b, a parametric curve (x(t), y(t)) from t = a to b (the distance travelled along a path), a polar curve r(θ) from θ = a to b (perimeter of a cardioid, length of a spiral), or a plotted curve by name (also a circle or ellipse, giving its perimeter, or a circle arc). Give exactly one curve: curve_name, function_string, x_expression with y_expression, or r_expression; the other curve fields are null. Expressions use the draw tools' syntax: every function with parentheses and every product with * (sin(x), 2*x, x*e^x, e^x or exp(x), |x| or abs(x), sqrt(x), cbrt(x) for a real cube root). Bounds are in radians and may be numbers or constant expressions such as 'pi/2' or '2*pi'. A range that traces a closed curve more than once (r = cos(θ) or 2*sin(3*θ) on 0 to 2π, which trace twice) returns traced_times and length_of_one_trace, the length of one period: the curve's perimeter unless the path runs back over itself (x = sin(t)^2, y = cos(t)^2 runs along a segment and back, so the curve is half as long). A curve that breaks (a jump, or a vertical asymptote such as 1/x across 0) or has no real point somewhere on the range is refused: measure each piece separately. For the length of a segment, side or polygon use the canvas coordinates instead; for a 1-D distance travelled from a velocity v(t), use numeric_integrate of abs(v(t)), and from velocity components dx/dt and dy/dt, numeric_integrate of sqrt((dx/dt)^2 + (dy/dt)^2): this tool takes positions, not velocities. For an exact closed form, integrate sqrt(1 + f'(x)^2) (or sqrt(x'(t)^2 + y'(t)^2)) with integrate and compare it with this length.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "curve_name": {
                        "type": ["string", "null"],
                        "description": "Name of a plotted function, piecewise function, parametric or polar curve, circle, circle arc or ellipse, as the canvas shows it. Null when the curve is given by expression.",
                    },
                    "function_string": {
                        "type": ["string", "null"],
                        "description": "y = f(x) as an expression in x, such as 'x^2' or 'sin(x)' (a leading 'y =' is allowed). Null otherwise.",
                    },
                    "x_expression": {
                        "type": ["string", "null"],
                        "description": "x(t) of a parametric curve, in t, such as 'cos(t)^3'. Give y_expression too. Null otherwise.",
                    },
                    "y_expression": {
                        "type": ["string", "null"],
                        "description": "y(t) of a parametric curve, in t, such as 'sin(t)^3'. Null otherwise.",
                    },
                    "r_expression": {
                        "type": ["string", "null"],
                        "description": "r(θ) of a polar curve, in θ or the word theta, such as '1 + cos(θ)'. Null otherwise.",
                    },
                    "lower_bound": {
                        "type": ["number", "string", "null"],
                        "description": "Start of the x, t or θ range: a number or a constant expression such as '0' or 'pi/2', in radians. Null uses the plotted curve's own start (0 for a parametric or polar expression); a function_string needs both bounds.",
                    },
                    "upper_bound": {
                        "type": ["number", "string", "null"],
                        "description": "End of the x, t or θ range: a number or a constant expression such as '2*pi', in radians. Null uses the plotted curve's own end (2π for a parametric or polar expression).",
                    },
                },
                "required": [
                    "curve_name",
                    "function_string",
                    "x_expression",
                    "y_expression",
                    "r_expression",
                    "lower_bound",
                    "upper_bound",
                ],
                "additionalProperties": False,
            },
        },
    },
]
