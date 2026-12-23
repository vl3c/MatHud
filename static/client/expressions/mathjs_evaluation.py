"""Numeric evaluation of an expression: math.js, or Python for the functions math.js lacks."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional, Union

from browser import window

from expressions.expression_functions import calls_python_only, rename_for_mathjs
from expressions.expression_validator import ExpressionValidator
from expressions.mathjs_functions import try_convert_to_number
from utils.cas.cas_text import top_level_items

Number = Union[int, float]


def evaluate(expression: str, variables: Optional[Dict[str, Number]] = None) -> Any:
    """Evaluate a mathematical expression numerically with optional variables.

    Uses Math.js for evaluation with expression validation and error handling.
    Supports complex mathematical expressions, functions, and variable substitution.
    For number theory functions (is_prime, prime_factors, etc.), uses Python evaluation.

    Args:
        expression (str): Mathematical expression string (e.g., "sin(x) + 2*y")
        variables (dict): Optional variable substitutions (e.g., {"x": 3.14, "y": 2})

    Returns:
        float or str: Numerical result or error message if evaluation fails
    """
    try:
        js_expression = ExpressionValidator.fix_math_expression(expression, python_compatible=False)
        python_expression = ExpressionValidator.fix_math_expression(expression, python_compatible=True)
        ExpressionValidator.validate_expression_tree(python_expression)
        if variables:
            # The expression's ϕ became φ, so the scope's names must too
            variables = {ExpressionValidator.normalize_unicode_name(name): value for name, value in variables.items()}

        # Check if expression contains Python-only functions (number theory; randint has no
        # inclusive math.js equivalent)
        if calls_python_only(expression):
            # Use Python evaluation for number theory functions
            result = ExpressionValidator.evaluate_expression(
                python_expression, variables.get("x", 0) if variables else 0, variables
            )
            # Preserve boolean and list types for better display
            if isinstance(result, bool):
                return "True" if result else "False"
            if isinstance(result, list):
                return str(result)
            return result

        # Map advertised names onto their math.js equivalents (trunc -> fix)
        js_expression = rename_for_mathjs(js_expression)

        try:
            if not variables:
                result = window.math.format(window.math.evaluate(js_expression))
            else:
                result = window.math.format(window.math.evaluate(js_expression, variables))
        except Exception as e:
            # Brython cannot convert integer-valued JS numbers >= 2^53 ("not a big int"),
            # so let math.js format such results before they cross into Python
            if "not a big int" not in str(e):
                raise
            formatted_expression = f"format({js_expression})"
            if not variables:
                result = window.math.evaluate(formatted_expression)
            else:
                result = window.math.evaluate(formatted_expression, variables)

        # math.format wraps string results (e.g. bin) in JSON quotes
        unquoted_result = _unquote_formatted_string(result)
        if unquoted_result is not None:
            return unquoted_result
        result = _unwrap_single_mode_result(js_expression, result)

        converted_result = try_convert_to_number(result)

        # Check for division by zero
        if (
            "lim" not in expression
            and "limit" not in expression
            and (
                converted_result == float("-inf")
                or converted_result == float("inf")
                or str(converted_result).lower() in ["-inf", "inf", "infinity", "-infinity"]
            )
        ):
            raise ZeroDivisionError()

        return converted_result
    except ZeroDivisionError:
        return (
            "Error: Result is infinite (division by zero, overflow, "
            "or a value outside the function's domain such as log(0))"
        )
    except OverflowError:
        return "Error: Overflow - the result is too large to represent"
    except Exception as e:
        return f"Error: {e} {getattr(e, 'message', str(e))}"


def _unquote_formatted_string(result: Any) -> Optional[str]:
    """Return the plain text of a JSON-quoted math.format string result, else None."""
    if not isinstance(result, str) or len(result) < 2 or result[0] != '"' or result[-1] != '"':
        return None
    try:
        unquoted = json.loads(result)
    except Exception:
        return result[1:-1]
    return unquoted if isinstance(unquoted, str) else None


def _unwrap_single_mode_result(js_expression: str, result: Any) -> Any:
    """Return the lone value of a top-level mode(...) result; math.js always returns an array of modes."""
    expression = js_expression.strip()
    if not expression.startswith("mode(") or not expression.endswith(")"):
        return result
    depth = 0
    for index, char in enumerate(expression[len("mode") :], start=len("mode")):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0 and index != len(expression) - 1:
                return result  # mode(...) is only part of a larger expression
    if not isinstance(result, str) or not (result.startswith("[") and result.endswith("]")):
        return result
    values = top_level_items(result[1:-1])
    return values[0] if len(values) == 1 else result
