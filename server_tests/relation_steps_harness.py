"""check_steps for equations and inequalities in CPython.

real_sets_harness evaluates expressions in x the way math.js does; here any letter may be the
unknown, and the polynomial parts are read from Python's syntax tree instead of math.js's.
Names math.js reads as constants (E, i) are refused before anything is evaluated, so the
stand-ins need not know them.
"""

from __future__ import annotations

import contextlib
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

from server_tests import real_sets_harness as harness
from expressions.compiled_expression import compile_expression, substitute_variable
from utils.algebra import polynomial_roots
from utils.cas.step_checker import StepChecker
from utils.cas.symbolic_checks import SymbolicChecks

RealFunction = Callable[[float], Optional[float]]


def _in_x(text: str, variable: str) -> str:
    return text if variable == "x" else str(substitute_variable(text, variable, "x"))


def _real_function(expression: str, variable: str, others: Optional[Sequence[str]] = None) -> Optional[RealFunction]:
    try:
        function: RealFunction = harness.evaluator(_in_x(str(expression), variable))
    except Exception:
        return None
    return function


def _function_of_letters(text: str) -> Callable[[Dict[str, float]], Optional[float]]:
    def evaluate(values: Dict[str, float]) -> Optional[float]:
        put_in = text
        for name, value in values.items():
            put_in = str(substitute_variable(put_in, name, f"({value!r})"))
        result: Optional[float] = harness._numeric_value(put_in)
        return result

    return evaluate


def _variables(expression: str) -> List[str]:
    try:
        return sorted(compile_expression(expression, ()).free_names)
    except Exception as error:
        raise ValueError(f"math.js: {error}") from None


def _math_tree(expression: str, variable: str) -> Any:
    return harness.ast_tree(_in_x(str(expression), variable))


@contextlib.contextmanager
def evaluated_here() -> Iterator[None]:
    """math.js's parts of the check answered by Python."""
    replaced: Dict[str, Callable[..., Any]] = {
        "numeric_value": harness._numeric_value,
        "real_function": _real_function,
        "function_of_letters": _function_of_letters,
        "expression_variables": _variables,
    }
    saved = {name: SymbolicChecks.__dict__[name] for name in replaced}
    tree = polynomial_roots._math_tree
    for name, function in replaced.items():
        setattr(SymbolicChecks, name, staticmethod(function))
    polynomial_roots._math_tree = _math_tree
    try:
        yield
    finally:
        for name, original in saved.items():
            setattr(SymbolicChecks, name, original)
        polynomial_roots._math_tree = tree


def check(steps: Sequence[str], given: Any = None) -> Any:
    with evaluated_here():
        return StepChecker.check_steps(list(steps), given)
