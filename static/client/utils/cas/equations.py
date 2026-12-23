"""The solve tool for one equation: SymPy's roots, checked, or numeric ones."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from browser import window

from expressions.expression_functions import rename_for_mathjs
from utils.cas.cas_numeric import format_complex
from utils.cas.cas_text import has_inequality, top_level_items
from utils.cas.inequality_solver import InequalitySolver
from utils.cas.numeric_equations import NumericEquations
from utils.cas.sympy_answers import error_text, missing_answer_reason, sympy_answer
from utils.cas.tool_input import normalize_symbols, normalize_variable


def solve(equation: str, variable: str, interval: Optional[str] = None) -> str:
    """Solve an equation, or an inequality (InequalitySolver), for a specific variable.

    The server's SymPy engine solves it (solveset; with an interval, the real roots in
    it), then each root is checked by substituting it back: roots that fail the equation
    or make it undefined (x = 1 in x/(x-1) = 2) are dropped and numerically equal roots
    are listed once. When SymPy has no list of roots (cos(x) = x), runs out of time or is
    unavailable, the real roots are found numerically (NumericEquations), and the answer
    says so.

    Args:
        equation (str): Mathematical equation (e.g., "x^2 + 2*x - 3 = 0"), or an
            inequality ("x^2 - 5x + 6 < 0", "1 < 2x+1 <= 5")
        variable (str): Variable to solve for (e.g., "x")
        interval (str): The interval the roots, or an inequality's answer, are restricted
            to ("[0, 2*pi]", brackets honoured), or None

    Returns:
        str: The roots as "[r1,r2,...]" ("[]" when there are none), a sentence for an
        identity, or an error message. When a periodic equation has many numeric roots,
        only those in [-2*pi, 2*pi] are listed, with a note saying so; with an interval,
        the real roots in it, with a note naming it. An inequality's solution set as
        inequalities and in interval notation (InequalitySolver.solve).
    """
    if not isinstance(equation, str):
        return "Error: The equation must be given as text."
    if has_inequality(normalize_symbols(equation)):
        return str(InequalitySolver.solve(equation, variable, interval))
    try:
        roots_window = InequalitySolver.window(interval)
    except ValueError as e:
        return f"Error: {e}"
    try:
        variable = normalize_variable(variable)
        InequalitySolver.refuse_misspellings(equation, variable)
        # the text the inequalities get: |x| bars, ln|x| and x(x+2) as products
        equation = InequalitySolver.prepared(equation)
    except Exception as e:
        return str(error_text(e))
    sides = [side.strip() for side in equation.split("=")]
    if len(sides) > 2:
        return "Error: An equation has at most one '='."
    if roots_window is not None:
        try:
            others = InequalitySolver.other_names(sides, variable)
        except ValueError:
            others = []  # left to the engines, which say what they cannot read
        if others:
            return (
                f"Error: solve lists the roots in an interval for equations in one variable; "
                f"besides {variable} it also contains {', '.join(others)}."
            )
    interval_args = InequalitySolver.sympy_interval_args(roots_window)
    answer = sympy_answer("solve", equation=equation, variable=variable, **interval_args)
    if answer is not None and answer.get("result") is not None:
        return _sympy_roots(answer["result"], sides, variable, roots_window)
    reason = missing_answer_reason(answer, "SymPy found no closed form")
    return str(NumericEquations.solve(sides, variable, roots_window, reason))


def _sympy_roots(solution: Dict[str, Any], sides: Sequence[str], variable: str, roots_window: Any = None) -> str:
    """SymPy's solution set as solve() reports it, its roots checked (_checked_roots).

    With roots_window (a real_sets.Window), SymPy listed the real roots in it: the checked
    roots are filtered to it again, and a note names it ("total" counts the roots when
    SymPy listed only the first ones).
    """
    if solution.get("identity"):
        return f"Every value of {variable} satisfies the equation (it is an identity)."
    roots = _checked_roots("[" + ",".join(solution.get("roots") or []) + "]", sides, variable, roots_window)
    if roots_window is not None:
        total = solution.get("total")
        listed = f"the first {len(solution.get('roots') or [])} of {total}" if total else "the"
        return f"{roots} ({listed} roots in {roots_window.text()})"
    window = solution.get("window")
    if not window:
        return roots
    general = solution.get("general")
    if not general:
        return f"{roots} (the roots in [-{window}, {window}]; there are infinitely many)"
    return f"{roots} (the roots in [-{window}, {window}]; all solutions: {', '.join(general)}, for any integer n)"


def _checked_roots(raw_solutions: str, sides: Sequence[str], variable: str, roots_window: Any = None) -> str:
    """A root list checked and tidied (see solve()); other text is returned unchanged.

    With roots_window (a real_sets.Window), only the real roots in it are kept, in order.
    """
    if not (raw_solutions.startswith("[") and raw_solutions.endswith("]")):
        return raw_solutions
    roots: List[Tuple[str, Optional[complex]]] = []
    for text in top_level_items(raw_solutions[1:-1]):
        value = complex_value(text)
        if value is not None:
            if _root_status(sides, variable, value) in ("fails", "undefined"):
                continue
            if _has_close_value(roots, value):
                continue
            if _is_real_root_written_with_i(text, value):
                # a real root written with i, 2*(-1)^(1/3)-style: give the number
                value = complex(value.real, 0.0)
                text = format_complex(value)
        roots.append((text, value))
    if roots_window is not None:
        roots = _roots_in_window(roots, roots_window)
    return "[" + ",".join(text for text, _ in roots) + "]"


def _roots_in_window(
    roots: List[Tuple[str, Optional[complex]]], roots_window: Any
) -> List[Tuple[str, Optional[complex]]]:
    """The real roots in roots_window, sorted; a root within rounding of an end counts as that end."""
    kept: List[Tuple[str, Optional[complex]]] = []
    for text, value in roots:
        if value is None or abs(value.imag) > 1e-12 * max(1.0, abs(value.real)):
            continue
        point = value.real
        ends = ((roots_window.lower, roots_window.lower_closed), (roots_window.upper, roots_window.upper_closed))
        for end, closed in ends:
            if math.isfinite(end) and abs(point - end) <= 1e-9 * max(1.0, abs(end)):
                point = end if closed else math.nan
        if not math.isnan(point) and roots_window.contains(point):
            kept.append((text, value))
    return sorted(kept, key=lambda item: item[1].real if item[1] is not None else 0.0)


def _is_real_root_written_with_i(text: str, value: complex) -> bool:
    return bool(re.search(r"(?<![A-Za-z0-9_])i(?![A-Za-z0-9_])", text)) and abs(value.imag) <= 1e-12 * max(
        1.0, abs(value.real)
    )


def complex_value(text: str) -> Optional[complex]:
    """A root's value as a complex number, or None when math.js cannot evaluate it (a parameter)."""
    try:
        value = window.math.evaluate(rename_for_mathjs(text))
    except Exception:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return complex(float(value), 0.0) if math.isfinite(value) else None
    try:
        result = complex(float(value.re), float(value.im))
    except Exception:
        return None
    return result if math.isfinite(result.real) and math.isfinite(result.imag) else None


def _has_close_value(roots: Sequence[Tuple[str, Optional[complex]]], value: complex) -> bool:
    return any(other is not None and abs(other - value) <= 1e-9 * max(1.0, abs(value)) for _, other in roots)


def _root_status(sides: Sequence[str], variable: str, value: complex) -> str:
    """ "holds", "fails", "undefined" (the equation is not finite there) or "unknown" (not checkable)."""
    sides = [rename_for_mathjs(side) for side in sides]
    point: Any = value.real if value.imag == 0 else window.math.complex(value.real, value.imag)
    scope = {variable: point}
    try:
        residual = window.math.abs(
            window.math.subtract(
                window.math.evaluate(sides[0], scope),
                window.math.evaluate(sides[1], scope) if len(sides) == 2 else 0,
            )
        )
        residual = float(residual)
    except Exception:
        return "unknown"
    if not math.isfinite(residual):
        return "undefined"
    holds = equation_holds(sides, scope)
    if holds is None:
        return "unknown"
    return "holds" if holds else "fails"


def equation_holds(sides: Sequence[str], scope: Dict[str, Any]) -> Optional[bool]:
    """Check lhs = rhs (or expression = 0) numerically with math.js.

    The tolerance also scales with how steeply the residual changes with each variable,
    so a root that is accurate to rounding error still passes when the equation has large
    coefficients (e.g. the small root of x^2 - 2000000*x + 1 = 0).
    Returns None when the equation cannot be evaluated for the given scope.
    """
    sides = [rename_for_mathjs(side) for side in sides]

    def residual_at(values: Dict[str, Any]) -> Any:
        lhs = window.math.evaluate(sides[0], values)
        rhs = window.math.evaluate(sides[1], values) if len(sides) == 2 else 0
        return window.math.subtract(lhs, rhs)

    try:
        lhs = window.math.evaluate(sides[0], scope)
        rhs = window.math.evaluate(sides[1], scope) if len(sides) == 2 else 0
        residual = float(window.math.abs(window.math.subtract(lhs, rhs)))
        scale = max(1.0, float(window.math.abs(lhs)), float(window.math.abs(rhs)))
    except Exception:
        return None
    if not math.isfinite(residual) or not math.isfinite(scale):
        return None
    for name, value in scope.items():
        try:
            size = max(1.0, float(window.math.abs(value)))
            step = 1e-7 * size
            forward = residual_at({**scope, name: window.math.subtract(value, -step)})
            backward = residual_at({**scope, name: window.math.subtract(value, step)})
            slope = float(window.math.abs(window.math.subtract(forward, backward))) / (2 * step)
        except Exception:
            continue
        if math.isfinite(slope):
            scale = max(scale, size * slope)
    return residual <= 1e-6 * scale
