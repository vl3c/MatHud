"""Systems of equations: SymPy, linear elimination, substitution or numeric solving."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

from browser import window

from expressions.compiled_expression import substitute_variable
from expressions.expression_functions import rename_for_mathjs
from expressions.expression_validator import ExpressionValidator
from numeric_solver import solve_numeric as _solve_numeric
from utils.algebra.linear_systems import solve_linear
from utils.algebra.polynomial_roots import equation_difference
from utils.cas.cas_numeric import format_number
from utils.cas.cas_text import top_level_items
from utils.cas.equations import complex_value, equation_holds, solve
from utils.cas.inequality_solver import InequalitySolver
from utils.cas.symbolic_checks import SymbolicChecks
from utils.cas.sympy_answers import sympy_answer
from utils.cas.tool_input import normalize_symbols, normalize_variable


def solve_system_of_equations(equations: Sequence[str]) -> str:
    """Solve a system of equations (a single equation in x is the intersection of y = lhs and y = rhs).

    The server's SymPy engine solves linear systems and systems of polynomials and their
    ratios (every solution, exact when short); each solution is checked by substituting
    it into every equation. Two equations where one gives y explicitly are solved by
    substituting it into the other (solve's one-variable path, numeric when SymPy has no
    closed form). Without SymPy, a linear system is solved by elimination
    (_numeric_linear_system). Anything else, or a system SymPy cannot answer, goes to the
    numeric solver (solve_numeric).

    Returns:
        "x = 3, y = 1"; "x1 = .., y1 = .., x2 = .., y2 = .." for several solutions; a
        sentence for no solution or infinitely many; solve_numeric's JSON; or "Error: ...".
    """
    if not isinstance(equations, list) or not equations or not all(isinstance(eq, str) for eq in equations):
        raise ValueError("Invalid input for equations. Expected a list of equations.")
    try:
        # Split single equation strings into two equations
        if len(equations) == 1 and "x" in equations[0] and "=" in equations[0]:
            eq1, eq2 = equations[0].split("=")
            equations = [eq1 + "= y", eq2 + "= y"]

        # read as solve reads an equation: |x| bars, x(x+1) as a product
        equations = [
            ExpressionValidator.fix_math_expression(InequalitySolver.prepared(eq), python_compatible=False)
            for eq in equations
        ]
        if any(len(eq.split("=")) > 2 for eq in equations):
            return "Error: An equation has at most one '='."
        glued = _glued_unknowns(equations)
        if glued:
            return (
                f"Error: {', '.join(glued)} would be read as one name; write products with * "
                f"({glued[0][0]}*{glued[0][1:]}), as in y = m*x + b."
            )
        answer = sympy_answer("solve_system", equations=";".join(equations))
        if answer is not None and "error" in answer:
            return f"Error: {answer['error']}"
        result = answer.get("result") if answer is not None else None
        if answer is None:  # SymPy unavailable: SymPy itself solves the linear systems it is asked
            result = _numeric_linear_system(equations)
        if isinstance(result, dict):
            text = _system_answer(result, equations)
            if text is not None:
                return text
        substituted = _solve_by_substitution(equations)
        if substituted is not None:
            return substituted
        return solve_numeric(equations)
    except Exception as e:
        return f"Error: {e}"


def _glued_unknowns(equations: Sequence[str]) -> List[str]:
    """Short names of letters that hold an unknown x, y or z the system also uses on its own,
    such as mx in y = mx + b beside y = -x + 3: solve refuses them, and a system would read
    them as parameters. Names in a system without that letter alone (xA and xB, vx and vy)
    are names."""
    names = {
        name for equation in equations for side in equation.split("=") for name in SymbolicChecks.free_variables(side)
    }
    unknowns = names & {"x", "y", "z"}
    return sorted(
        name
        for name in names
        if 1 < len(name) <= _MAX_GLUED_LENGTH and name.isalpha() and any(unknown in name for unknown in unknowns)
    )


# Longer names (area, years) are names, not glued products.
_MAX_GLUED_LENGTH = 3


def _numeric_linear_system(equations: Sequence[str]) -> Optional[Dict[str, Any]]:
    """The answer of a linear system without SymPy (utils.algebra.linear_systems.solve_linear), every
    name an unknown; None unless each equation is linear, checked at sample points."""
    differences = [equation_difference(equation.split("=")) for equation in equations]
    names = sorted({name for difference in differences for name in SymbolicChecks.free_variables(difference)})
    if not names or len(names) > _MAX_LINEAR_UNKNOWNS:
        return None
    if any(name in ("x", "y", "z", "t") for name in names) and not set(names) <= {"x", "y", "z", "t"}:
        return None  # parameters (x + y = a) or a glued product (xy = 6): not for elimination
    try:
        compiled = [window.math.compile(rename_for_mathjs(difference)) for difference in differences]
    except Exception:
        return None

    def value(index: int, point: Sequence[float]) -> Optional[float]:
        try:
            result = compiled[index].evaluate({name: coordinate for name, coordinate in zip(names, point)})
        except Exception:
            return None
        if isinstance(result, bool) or not isinstance(result, (int, float)) or not math.isfinite(result):
            return None
        return float(result)

    origin = [0.0] * len(names)
    units = [[1.0 if other == column else 0.0 for other in range(len(names))] for column in range(len(names))]
    # spread out, so a kink (max(x, 1)) or a jump between them is noticed
    checks = [
        [0.37 + 0.71 * column for column in range(len(names))],
        [-1.3 + 0.53 * column for column in range(len(names))],
        [7.3 - 2.9 * column for column in range(len(names))],
        [-23.1 + 9.7 * column for column in range(len(names))],
        [101.7 * (-1) ** column for column in range(len(names))],
    ]
    coefficients: List[List[float]] = []
    constants: List[float] = []
    for index in range(len(differences)):
        at_origin = value(index, origin)
        at_units = [value(index, unit) for unit in units]
        if at_origin is None or any(item is None for item in at_units):
            return None
        row = [cast(float, item) - at_origin for item in at_units]
        for point in checks:
            expected = at_origin + sum(a * p for a, p in zip(row, point))
            actual = value(index, point)
            size = max(1.0, abs(at_origin), sum(abs(a * p) for a, p in zip(row, point)))
            if actual is None or abs(actual - expected) > 1e-9 * size:
                return None  # not linear
        coefficients.append(row)
        constants.append(-at_origin)
    return dict(solve_linear(coefficients, constants, names))


# A system with more names than this is not tried as a linear system without SymPy.
_MAX_LINEAR_UNKNOWNS = 6


def _system_answer(result: Dict[str, Any], equations: Sequence[str]) -> Optional[str]:
    """SymPy's solve_system result as the answer text, its solutions checked by substitution;
    None when no solution it gave holds (the numeric solver then answers)."""
    if result.get("none"):
        return "No solution: the equations are inconsistent (they contradict each other)."
    if result.get("infinite"):
        return _infinite_system_answer(result)
    solutions = [
        solution
        for solution in result.get("solutions") or []
        if _system_solution_holds(solution, equations) is not False
    ]
    if not solutions:
        if result.get("solutions"):
            return None  # every solution failed the check
        count = int(result.get("complex") or 0)
        if count:
            return f"No real solution (the equations have {count} complex solution{'s' if count != 1 else ''})."
        return "No real solution."
    if len(solutions) == 1:
        return ", ".join(f"{name} = {value}" for name, value in solutions[0].items())
    return ", ".join(
        f"{name}{index} = {value}"
        for index, solution in enumerate(solutions, start=1)
        for name, value in solution.items()
    )


def _infinite_system_answer(result: Dict[str, Any]) -> str:
    free = [str(name) for name in result.get("free") or []]
    any_free = ", ".join(free)
    if result.get("curves"):
        branches = " or ".join(
            ", ".join(f"{name} = {value}" for name, value in curve.items()) for curve in result["curves"]
        )
        return f"Infinitely many solutions (whole curves of them): {branches}, for any {any_free}."
    general = result.get("general") or {}
    rank = int(result.get("rank") or len(general))
    unknowns = len(general) + len(free)
    values = ", ".join(f"{name} = {value}" for name, value in general.items())
    return (
        f"Infinitely many solutions: the equations are dependent ({rank} independent "
        f"equation{'s' if rank != 1 else ''} for {unknowns} unknowns): {values}, for any {any_free}."
    )


# Values given to the parameters of a solution (x = a/2 + 1/2) to check it numerically.
_PARAMETER_SAMPLES = (0.7310, 1.4142, 2.2360)


def _system_solution_holds(solution: Dict[str, str], equations: Sequence[str]) -> Optional[bool]:
    """Whether every equation holds at the solution; values naming parameters are checked at a
    few sample values of the parameters. None when it cannot be evaluated."""
    names = set(solution)
    parameters = sorted(
        {
            name
            for text in list(solution.values()) + list(equations)
            for name in SymbolicChecks.free_variables(text)
            if name not in names
        }
    )
    for sample in _PARAMETER_SAMPLES:
        scope: Dict[str, Any] = {name: sample + 0.1 * index for index, name in enumerate(parameters)}
        try:
            for name, value in solution.items():
                computed = window.math.evaluate(rename_for_mathjs(str(value)), scope)
                if isinstance(computed, bool) or not isinstance(computed, (int, float)):
                    return None
                scope[name] = float(computed)
        except Exception:
            return None
        for equation in equations:
            holds: Optional[bool] = equation_holds(equation.split("="), scope)
            if holds is not True:
                return holds
        if not parameters:
            break
    return True


_Y_TOKEN_PATTERN = r"(?<![A-Za-z_])y(?![A-Za-z_])"


def _explicit_y_expression(equation: str) -> Optional[str]:
    """Return f(x) when the equation is literally 'y = f(x)' or 'f(x) = y', else None."""
    sides = [side.strip() for side in equation.split("=")]
    if len(sides) != 2:
        return None
    for side, other in ((sides[0], sides[1]), (sides[1], sides[0])):
        if side == "y" and other and not re.search(_Y_TOKEN_PATTERN, other):
            return other
    return None


def _solve_by_substitution(equations: Sequence[str]) -> Optional[str]:
    """Two equations in x and y where one is 'y = f(x)': f substituted into the other and the
    result solved for x like solve() (SymPy, else numerically), y = f(x) at each real root.

    Returns the answer text (with solve's note, when it has one), or None when no equation
    is explicit in y or solve gives no list of roots.
    """
    if len(equations) != 2:
        return None
    explicit_forms = [_explicit_y_expression(eq) for eq in equations]
    index = next((i for i, form in enumerate(explicit_forms) if form is not None), None)
    if index is None:
        return None
    y_expression = str(explicit_forms[index])
    other_sides = equations[1 - index].split("=") + (["0"] if "=" not in equations[1 - index] else [])
    substituted = [re.sub(_Y_TOKEN_PATTERN, f"({y_expression})", side) for side in other_sides]
    answer = solve(f"{substituted[0]} = {substituted[1]}", "x")
    if not answer.startswith("["):
        return None
    listed, _, note = answer.partition("]")
    solutions: List[Tuple[str, str]] = []
    for x_text in top_level_items(listed[1:]):
        x_value = complex_value(x_text)
        if x_value is None or abs(x_value.imag) > 1e-12 * max(1.0, abs(x_value.real)):
            continue
        y_value = complex_value(_substituted_y(y_expression, x_value.real))
        if y_value is None or abs(y_value.imag) > 1e-12 * max(1.0, abs(y_value.real)):
            continue
        scope = {"x": x_value.real, "y": y_value.real}
        if all(equation_holds(eq.split("="), scope) is not False for eq in equations):
            solutions.append((x_text, format_number(y_value.real)))
    if not solutions:
        return f"No real solution{note.strip() and ' ' + note.strip()}"
    if len(solutions) == 1:
        text = f"x = {solutions[0][0]}, y = {solutions[0][1]}"
    else:
        text = ", ".join(f"x{i} = {x}, y{i} = {y}" for i, (x, y) in enumerate(solutions, start=1))
    return str(text + note)


def _substituted_y(y_expression: str, x_value: float) -> str:
    """f(x) with x replaced by the number, for math.js."""
    return str(substitute_variable(y_expression, "x", f"({x_value!r})"))


def solve_numeric(
    equations: Sequence[str],
    variables: Optional[Sequence[str]] = None,
    initial_guesses: Optional[Sequence[Sequence[float]]] = None,
    tolerance: float = 1e-10,
    max_iterations: int = 50,
) -> str:
    """Numerically solve a system of equations using multi-start Newton-Raphson.

    Use for transcendental, mixed nonlinear, or systems that can't be solved
    symbolically. Supports any number of variables.

    Args:
        equations: List of equation strings. Use '=' for equations.
            If no '=' is present, the expression is assumed equal to 0.
        variables: Optional list of variable names (auto-detected if not provided).
        initial_guesses: Optional list of starting point vectors.
        tolerance: Convergence tolerance for residuals.
        max_iterations: Maximum Newton-Raphson iterations per starting point.

    Returns:
        JSON string with solutions, variables, and method information.
    """
    if isinstance(equations, list):
        equations = [normalize_symbols(equation) for equation in equations]
    if isinstance(variables, list):
        variables = [normalize_variable(variable) for variable in variables]
    return str(_solve_numeric(equations, variables, initial_guesses, tolerance, max_iterations))
