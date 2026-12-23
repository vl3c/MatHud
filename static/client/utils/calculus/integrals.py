"""The integrate tool: SymPy's antiderivative, checked, and numeric definite integrals."""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Dict, Optional, Union, cast

from browser import window

from expressions.expression_functions import rename_for_mathjs
from expressions.expression_validator import ExpressionValidator
from utils.calculus.mathjs_probes import compiled_evaluator
from utils.calculus.numeric_integration import integrate as integrate_numeric
from utils.cas.symbolic_checks import AGREEMENT, SymbolicChecks
from utils.cas.tool_input import normalize_bound, normalize_symbols, normalize_variable, symbolic_input
from utils.cas.sympy_answers import (
    error_text,
    missing_answer_reason,
    no_answer_message,
    rejected_result_message,
    sympy_answer,
)

Number = Union[int, float]

MAX_NUMERIC_INTEGRATION_STEPS = 10000

# An integer, a decimal number or a fraction of small integers
_PLAIN_VALUE = re.compile(r"^-?[0-9]+(\.[0-9]+|/[0-9]{1,4})?$")


def integral(
    expression: str,
    variable: str,
    lower_bound: Optional[Union[Number, str]] = None,
    upper_bound: Optional[Union[Number, str]] = None,
) -> str:
    """Calculate the integral of a mathematical expression.

    The server's SymPy engine integrates. An antiderivative is checked by differentiating
    it back numerically, and a definite integral against adaptive Gauss-Kronrod
    quadrature. A definite integral without an exact value (sin(x^2), or SymPy unavailable)
    is computed numerically and marked as such.

    Args:
        expression (str): Mathematical expression to integrate
        variable (str): Variable of integration (e.g., "x")
        lower_bound: Optional lower bound for definite integral, a number or text ("pi/2", "-Infinity")
        upper_bound: Optional upper bound for definite integral, likewise

    Returns:
        str: Integral result as string or error message
    """
    if (lower_bound is None) != (upper_bound is None):
        return "Error: A definite integral needs both lower_bound and upper_bound; give neither for an antiderivative."
    try:
        expression, variable = symbolic_input(expression), normalize_variable(variable)
        lower_bound, upper_bound = (
            normalize_bound(lower_bound),
            normalize_bound(upper_bound),
        )
    except Exception as e:
        return str(error_text(e))
    bounds: Dict[str, Optional[str]] = (
        {} if lower_bound is None else {"lower": str(lower_bound), "upper": str(upper_bound)}
    )
    answer = sympy_answer("integrate", expression=expression, variable=variable, **bounds)
    result = answer.get("result") if answer is not None else None
    if lower_bound is not None:
        reason = missing_answer_reason(answer, "SymPy found no closed form")
        return _definite_integral(expression, variable, lower_bound, upper_bound, result, reason)
    refusal = no_answer_message(answer, f"the integral of {expression}")
    if refusal is not None:
        return str(refusal)
    if result is None:
        return _no_antiderivative_message(expression)
    if SymbolicChecks.antiderivative_matches(result, expression, variable) is False:
        return str(rejected_result_message(f"the integral of {expression}", str(result)))
    return str(result)


def _no_antiderivative_message(expression: str) -> str:
    return (
        f"Error: SymPy found no closed-form antiderivative of {expression}. "
        "Give lower_bound and upper_bound to get a definite integral numerically."
    )


def _definite_integral(
    expression: str,
    variable: str,
    lower_bound: Union[Number, str],
    upper_bound: Union[Number, str],
    exact_text: Optional[str],
    reason: str = "SymPy found no closed form",
) -> str:
    """The exact value (exact_text) when it matches adaptive quadrature, else the quadrature
    value (its note giving reason when there is no exact value) or an error."""
    bounds = f"[{lower_bound}, {upper_bound}]"
    a, b = SymbolicChecks.numeric_value(lower_bound), SymbolicChecks.numeric_value(upper_bound)
    if a is not None and b is not None:
        singular_point = _find_interior_singularity(expression, variable, a, b)
        if singular_point is not None:
            return (
                f"Error: The integrand {expression} is singular or undefined near {variable} = {singular_point:.6g} "
                f"inside {bounds}, so this is an improper integral that may diverge; "
                "the antiderivative cannot be evaluated across it."
            )
    symbolic_text = exact_text
    symbolic = SymbolicChecks.numeric_value(symbolic_text) if symbolic_text is not None else None
    estimate = SymbolicChecks.numeric_integral(expression, variable, a, b) if a is not None and b is not None else None
    if estimate is None or not estimate["converged"]:
        if symbolic is not None and (
            estimate is None or abs(symbolic - estimate["value"]) <= 1e-3 * max(1.0, abs(symbolic))
        ):
            return _with_decimal_value(str(symbolic_text), symbolic)
        if symbolic_text is not None and (
            a is None or b is None or SymbolicChecks.free_variables(expression) not in ([], [variable])
        ):
            return str(symbolic_text)  # a parameter in the integrand or a bound: no numeric check is possible
        if symbolic_text in ("Infinity", "-Infinity"):
            return f"{symbolic_text} (the integral diverges)"
        unknown = "" if symbolic_text is not None else f" ({reason})"
        return (
            f"Error: The definite integral of {expression} over {bounds} could not be computed{unknown}: it is "
            "likely improper (the integrand blows up or is not real in the interval) and may diverge."
        )
    value = estimate["value"]
    if symbolic is not None and abs(symbolic - value) <= AGREEMENT * max(1.0, abs(value)):
        return _with_decimal_value(str(symbolic_text), symbolic)
    if symbolic_text is not None and _mathjs_fails(symbolic_text):
        # An exact value math.js cannot evaluate (Si(1), fresnels(...)): give both
        return f"{symbolic_text} (about {value:.12g} numerically)"
    if symbolic_text is not None:
        reason = f"the symbolic result {symbolic_text} does not match it"
    return f"{value:.12g} (computed numerically; {reason})"


def _with_decimal_value(exact_text: str, value: float) -> str:
    """The exact value, with its decimal value unless it is infinite, a plain number or a short fraction."""
    if not math.isfinite(value) or _PLAIN_VALUE.match(exact_text):
        return exact_text
    return f"{exact_text} (about {value:.12g})"


def _mathjs_fails(text: str) -> bool:
    """True when math.js raises on text (an unknown function such as Si), not when it gives a value."""
    try:
        window.math.evaluate(rename_for_mathjs(text))
    except Exception:
        return True
    return False


def _find_interior_singularity(
    expression: str,
    variable: str,
    lower_bound: Union[Number, str],
    upper_bound: Union[Number, str],
) -> Optional[float]:
    """Scan the integrand on a fine grid for interior points where it is undefined or blows up.

    Returns the approximate location of such a point, or None when the integrand looks
    finite inside the interval or cannot be evaluated numerically. Singularities exactly
    at an endpoint are ignored; they are handled by the antiderivative evaluation.
    """
    try:
        compiled = window.math.compile(rename_for_mathjs(ExpressionValidator.fix_math_expression(str(expression))))
        a = float(window.math.evaluate(rename_for_mathjs(str(lower_bound))))
        b = float(window.math.evaluate(rename_for_mathjs(str(upper_bound))))
        if not (math.isfinite(a) and math.isfinite(b)) or a == b:
            return None

        def value_at(x: float) -> Optional[float]:
            value = compiled.evaluate({variable: x})
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None  # complex or non-numeric: undefined over the reals
            return float(value)

        steps = 2000
        step = (b - a) / steps
        xs = [a + k * step for k in range(steps + 1)]
        raw_values = [value_at(x) for x in xs]
        finite_magnitudes = sorted(abs(v) for v in raw_values if v is not None and math.isfinite(v))
        typical_scale = finite_magnitudes[len(finite_magnitudes) // 2] if finite_magnitudes else 0.0
        probe_step = 1e-7 * abs(b - a)

        def magnitude(x: float, value: Optional[float] = None) -> Optional[float]:
            if value is None:
                value = value_at(x)
            if value is not None and math.isnan(value):
                # 0/0 at a removable point (e.g. sin(x)/x at 0) is NaN but not a singularity
                value = _removable_limit(value_at, x, probe_step, typical_scale)
            if value is None or not math.isfinite(value):
                return None
            return abs(value)

        values = [magnitude(x, value) for x, value in zip(xs, raw_values)]
        for k in range(1, steps):
            if values[k] is None:
                return xs[k]

        # Zoom into the largest local maxima of |f|: a pole keeps growing, a smooth peak does not
        def at(k: int) -> float:
            value = values[k]
            return math.inf if value is None else value

        peaks = [k for k in range(1, steps) if at(k) >= at(k - 1) and at(k) >= at(k + 1)]
        peaks.sort(key=at, reverse=True)
        for k in peaks[:20]:
            lo, hi = sorted((xs[k - 1], xs[k + 1]))
            location = _refine_blow_up(magnitude, lo, hi, at(k))
            if location is not None and min(abs(location - a), abs(location - b)) > abs(step) * 1e-6:
                return location
        return None
    except Exception:
        return None


def _removable_limit(
    value_at: Callable[[float], Optional[float]], x: float, probe_step: float, typical_scale: float
) -> Optional[float]:
    """Return the limit of f at x when f is undefined there but continuous around it, else None.

    f is probed at x +/- h and x +/- 2h: a removable point gives four nearly equal finite
    values, while a pole or a jump makes them differ markedly.
    """
    h = max(probe_step, 1e-12 * max(1.0, abs(x)))
    probes = [value_at(x + offset) for offset in (-2 * h, -h, h, 2 * h)]
    finite = [p for p in probes if p is not None and math.isfinite(p)]
    if len(finite) != len(probes):
        return None
    tolerance = 1e-3 * max(typical_scale, max(abs(p) for p in finite))
    if max(finite) - min(finite) > tolerance:
        return None
    return (finite[1] + finite[2]) / 2


def _refine_blow_up(magnitude: Any, lo: float, hi: float, grid_value: float) -> Optional[float]:
    """Ternary-search the maximum of |f| on [lo, hi]; return its location if it grows without bound.

    magnitude(x) returns |f(x)|, or None where f is undefined or infinite.
    """
    for _ in range(100):
        m1 = lo + (hi - lo) / 3
        m2 = hi - (hi - lo) / 3
        v1 = magnitude(m1)
        if v1 is None:
            return m1
        v2 = magnitude(m2)
        if v2 is None:
            return m2
        if v1 < v2:
            lo = m1
        else:
            hi = m2
    peak_location = (lo + hi) / 2
    peak = magnitude(peak_location)
    if peak is None or peak > 1e6 * max(1.0, grid_value):
        return peak_location
    return None


def numeric_integrate(
    expression: str,
    variable: str,
    lower_bound: Number,
    upper_bound: Number,
    method: Optional[str] = "simpson",
    steps: Optional[int] = 200,
) -> Dict[str, Number]:
    """Numerically integrate an expression over a finite interval.

    This is intended for fast approximation workflows where symbolic
    integration is unnecessary or unavailable. None method or steps take
    the defaults; equal bounds give 0 and reversed bounds the negated value;
    an integrand singular inside the interval raises ValueError.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("expression must be a non-empty string")
    if not isinstance(variable, str) or not variable.strip():
        raise ValueError("variable must be a non-empty string")
    expression, variable = normalize_symbols(expression), normalize_variable(variable)

    lower = float(lower_bound)
    upper = float(upper_bound)
    if not math.isfinite(lower) or not math.isfinite(upper):
        raise ValueError("lower_bound and upper_bound must be finite")
    if steps is None:
        steps = 200
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise TypeError("steps must be an integer")
    if steps <= 0:
        raise ValueError("steps must be positive")
    if steps > MAX_NUMERIC_INTEGRATION_STEPS:
        raise ValueError(f"steps cannot exceed {MAX_NUMERIC_INTEGRATION_STEPS}")

    # read as the symbolic tools read it: ln, n!, x(x+1) and |x| as math.js has them
    text = ExpressionValidator.fix_math_expression(symbolic_input(expression))
    others = [name for name in SymbolicChecks.free_variables(text) if name != variable]
    if others:
        raise ValueError(f"the integrand may contain only {variable}; it also contains {', '.join(others)}")
    integrand = compiled_evaluator(text)

    def eval_fn(x: float) -> float:
        return cast(float, integrand({variable: x}))

    result = integrate_numeric(
        eval_fn=eval_fn,
        lower_bound=lower,
        upper_bound=upper,
        method=method,
        steps=steps,
    )
    payload: Dict[str, Any] = {
        "value": result["value"],
        "error_estimate": result["error_estimate"],
        "steps": result["steps"],
    }
    if "warning" in result:
        payload["warning"] = result["warning"]
    return payload
