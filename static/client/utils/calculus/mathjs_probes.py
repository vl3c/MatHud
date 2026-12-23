"""Fast evaluators of an expression at many points, compiled by math.js."""

from __future__ import annotations

import math
from typing import Any, Callable, List, Optional

from browser import window

from expressions.expression_functions import rename_for_mathjs
from expressions.expression_validator import ExpressionValidator


def singularity_probe_evaluator(function_string: str) -> Optional[Callable[[float], Optional[float]]]:
    """Return f as a probe: a float, inf on overflow, or None where f is undefined or not real."""
    try:
        base_function = ExpressionValidator.parse_function_string(function_string)
    except Exception:
        return None

    def evaluate(x: float) -> Optional[float]:
        try:
            value = base_function(x)
        except OverflowError:
            return float("inf")
        except Exception:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        value = float(value)
        return None if math.isnan(value) else value

    return evaluate


# Brython cannot bring a JavaScript number of magnitude 2^53 or more into Python (every such
# double is integer-valued and it raises "not a big int"), so such a value is computed again
# divided by 2^1000, which is exact, and scaled back.
_BIG_NUMBER_SCALE = 2.0**1000


def compiled_evaluator(expression: str) -> Callable[[Any], Any]:
    """math.js compile(expression).evaluate as a function of the scope, safe for values >= 2^53.

    Raises what math.js raises when compiling; the returned function raises what
    evaluate raises, except Brython's "not a big int". Functions math.js knows under another
    name are renamed first (trunc -> fix).
    """
    expression = rename_for_mathjs(expression)
    compiled = window.math.compile(expression)
    scaled: List[Any] = []

    def evaluate(scope: Any) -> Any:
        try:
            return compiled.evaluate(scope)
        except Exception as error:
            if "not a big int" not in str(error):
                raise
        if not scaled:
            scaled.append(window.math.compile(f"({expression}) / 2^1000"))
        value = scaled[0].evaluate(scope)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return value
        return float(value) * _BIG_NUMBER_SCALE

    return evaluate


def mathjs_probe_evaluator(expression: str, variable: str = "x") -> Optional[Callable[[float], Optional[float]]]:
    """Return f compiled by math.js as a probe: a float, or None where f fails or is not real.

    math.js computes with IEEE floats, so an overflow is inf and carries through the rest of
    the expression (1/(1 + exp(-x)) is 0 where exp(-x) overflows), and inf/inf is NaN.
    Python floats raise OverflowError instead, which loses the value of the whole expression.
    """
    try:
        compiled = window.math.compile(rename_for_mathjs(ExpressionValidator.fix_math_expression(str(expression))))
    except Exception:
        return None
    probe = _javascript_probe()

    def evaluate(point: float) -> Optional[float]:
        value = probe(compiled, variable, point)
        if isinstance(value, str):
            return float(value) if value else None  # "" for no real value
        return float(value)

    return evaluate


# The probe runs in JavaScript: a value of 2^53 or more comes back as text, since Brython
# turns a whole JavaScript number into an int and raises "not a big int" past 2^53 (the
# exception made sampling e^x up to x = 700 take 0.3 s); failures and non-real values are
# "" (Brython does not read a returned null as None).
_PROBE_SOURCE = (
    "var scope = {}; scope[name] = x; var v;"
    " try { v = compiled.evaluate(scope); } catch (e) { return ''; }"
    " if (typeof v !== 'number') return '';"
    " return (isFinite(v) && Math.abs(v) >= 9007199254740992) ? String(v) : v;"
)
_probe_function: List[Any] = []


def _javascript_probe() -> Any:
    if not _probe_function:
        _probe_function.append(window.Function("compiled", "name", "x", _PROBE_SOURCE))
    return _probe_function[0]
