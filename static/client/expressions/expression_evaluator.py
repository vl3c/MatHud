"""
MatHud Mathematical Expression Evaluator

Handles evaluation of mathematical expressions and function calls within the canvas system.
Supports both numeric computations and custom function evaluation with error handling.

Evaluation Types:
    - Numeric expressions: Basic mathematical operations with variables
    - Function expressions: Canvas-defined functions with argument substitution
    - Hybrid evaluation: Fallback from numeric to function evaluation

Dependencies:
    - expressions.mathjs_evaluation: Numeric evaluation
    - re: Regular expression parsing for function calls
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Union, cast

import math
import re

from expressions.mathjs_evaluation import evaluate

if TYPE_CHECKING:
    from view.canvas import Canvas


class ExpressionEvaluator:
    """Handles evaluation of mathematical expressions and custom functions.

    Provides static methods for evaluating numeric expressions and canvas-defined
    functions with comprehensive error handling and type consistency.
    """

    @staticmethod
    def evaluate_numeric_expression(expression: str, variables: Dict[str, Any]) -> float:
        """Evaluates a numeric mathematical expression with variable substitution.

        Ensures consistent float return type.

        Args:
            expression (str): Mathematical expression string to evaluate
            variables (dict): Dictionary of variable names to values for substitution

        Returns:
            float: The computed numeric result
        """
        result: Any = evaluate(expression, variables)
        # Convert numeric results to float for consistency
        if isinstance(result, (int, float)):
            result = float(result)
        return cast(float, result)

    @staticmethod
    def evaluate_function(expression: str, canvas: "Canvas") -> float:
        """Evaluates a function expression using canvas-defined functions.

        Parses function call syntax and evaluates using functions stored in the canvas.

        Args:
            expression (str): Function expression in format "function_name(argument)"
            canvas (Canvas): Canvas instance containing function definitions

        Returns:
            float: The computed function result

        Raises:
            ValueError: If canvas is None, expression format is invalid, or function not found
        """
        if canvas is None:
            raise ValueError("Cannot evaluate function: no canvas available")

        functions = canvas.get_drawables_by_class_name("Function")
        # Split the expression into function name and argument
        match: Optional[re.Match[str]] = re.match(r"(\w+)\((.+)\)", expression)
        if match:
            function_name: str
            argument: str
            function_name, argument = match.groups()
        else:
            raise ValueError(f"Invalid function expression: {expression}")

        for function in functions:
            if function.name.lower() == function_name.lower():
                # If the function name matches, evaluate the function
                try:
                    argument_val: float = float(argument)  # Convert argument to float
                    result: Any = function.function(argument_val)
                    # Convert result to float for consistency
                    if isinstance(result, (int, float)):
                        result = float(result)
                    return cast(float, result)
                except ValueError:
                    raise ValueError(f"Invalid argument for function: {argument}")

        # If we get here, no matching function was found
        raise ValueError(f"No function found with name: {function_name}")

    @staticmethod
    def _is_canvas_function_call(expression: str, canvas: "Canvas") -> bool:
        """Return True when the expression is a call to a function defined on the canvas."""
        match: Optional[re.Match[str]] = re.match(r"(\w+)\((.+)\)", expression)
        if not match:
            return False
        function_name: str = match.group(1).lower()
        functions = canvas.get_drawables_by_class_name("Function")
        return any(function.name.lower() == function_name for function in functions)

    @staticmethod
    def _defined(result: Any) -> Union[float, str]:
        """The result, or an error message in place of the "not a number" that 0/0 gives."""
        if isinstance(result, float) and math.isnan(result):
            return "Error: Result is undefined (such as 0/0, infinity - infinity, or a value outside the domain)"
        return cast(Union[float, str], result)

    @staticmethod
    def evaluate_expression(
        expression: str, variables: Optional[Dict[str, Any]] = None, canvas: Optional["Canvas"] = None
    ) -> Union[float, str]:
        """Main method to evaluate expressions with fallback from numeric to function evaluation.

        First attempts numeric evaluation, then falls back to function evaluation if available.
        Provides comprehensive error handling with user-friendly messages.

        Args:
            expression (str): Expression to evaluate (numeric or function call)
            variables (dict, optional): Variable substitutions for numeric expressions
            canvas (Canvas, optional): Canvas instance for function evaluation

        Returns:
            float or str: Computed result or error message
        """
        numeric_error: Optional[str] = None
        try:
            # First, try to evaluate the expression as a numeric expression
            numeric_result: float = ExpressionEvaluator.evaluate_numeric_expression(expression, variables or {})
            # A result of 0 is valid; only a missing result or an error string is a failure
            if numeric_result is None or (isinstance(numeric_result, str) and "Error" in numeric_result):
                if isinstance(numeric_result, str):
                    numeric_error = numeric_result
                raise ValueError("Error evaluating numeric expression")
            return ExpressionEvaluator._defined(numeric_result)
        except Exception as e:
            bad_result_msg: str = "Sorry, that's not a supported mathematical expression."
            try:
                # If numeric evaluation fails and we have a canvas, try to evaluate as a function
                if canvas is not None:
                    # Keep the explicit numeric error (e.g. overflow in exp) unless the expression calls a
                    # canvas function or an unrecognised function, where the function lookup error applies
                    if (
                        numeric_error
                        and "Disallowed function" not in numeric_error
                        and not ExpressionEvaluator._is_canvas_function_call(expression, canvas)
                    ):
                        return numeric_error
                    function_result: float = ExpressionEvaluator.evaluate_function(expression, canvas)
                    if function_result is None:
                        return bad_result_msg
                    return ExpressionEvaluator._defined(function_result)
                else:
                    # Without a canvas there are no canvas functions to try: report the numeric error
                    # itself (e.g. "Result is infinite" for 1/0, "Undefined symbol x" for 3x)
                    return numeric_error or f"{bad_result_msg} Error: {str(e)}"
            except Exception as e:
                exception_details: str = str(e).split(":", 1)[0]
                error_result: str = f"{bad_result_msg} Exception for ({expression}): {exception_details}."
                return error_result
