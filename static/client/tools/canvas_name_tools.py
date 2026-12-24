"""The math tools, reading names of drawings in their expressions, as FunctionRegistry binds them.

``reading_canvas_names(canvas, tool_name, tool)`` wraps a tool so that f(x+h) of a plotted
function f and A.x of a point A reach it as expressions (expressions/canvas_names.py says how each
name is read and what is refused). A text without such names is passed on unchanged.

Parameters (sliders) in a call that names a drawing: derive, simplify, expand, factor and
check_steps keep them as letters, so derive gives 2*a*x for a*x^2. The other tools answer for
the curve as it is plotted, at the current values, since an area, a limit or a number of roots
can depend on them (1/(x^2+a) has no single formula). The tool's own variable stays a letter,
and so does a slider that a system solves for (_system_values).

No browser imports, so server-side pytest can import it.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from expressions import compiled_expression
from expressions.canvas_names import CanvasNames, PlottedFunction, names_read, plotted_function

if TYPE_CHECKING:
    from view.canvas import Canvas


class _Texts(NamedTuple):
    """How a tool takes its expressions.

    Attributes:
        parameters: The tool's parameter names in order.
        read: The parameters that hold an expression, an equation or a list of them.
        variable: The parameter naming the tool's variable, or a list of them.
        parameter_values: Sliders are read at their values, not as letters.
        system: The tool's unknowns are the letters of its equations.
    """

    parameters: Tuple[str, ...]
    read: Tuple[str, ...]
    variable: Optional[str] = None
    parameter_values: bool = False
    system: bool = False


class _Reading(NamedTuple):
    """One way to read the sliders in a call.

    Attributes:
        values_of: The sliders read at their values; the others stay letters.
        determined: A system has at least as many equations as unknowns this way.
    """

    values_of: Tuple[str, ...]
    determined: bool = False


_TOOLS: Dict[str, _Texts] = {
    "derive": _Texts(("expression", "variable"), ("expression",), "variable"),
    "limit": _Texts(
        ("expression", "variable", "value_to_approach"),
        ("expression", "value_to_approach"),
        "variable",
        parameter_values=True,
    ),
    "integrate": _Texts(
        ("expression", "variable", "lower_bound", "upper_bound"),
        ("expression", "lower_bound", "upper_bound"),
        "variable",
        parameter_values=True,
    ),
    "numeric_integrate": _Texts(
        ("expression", "variable", "lower_bound", "upper_bound", "method", "steps"),
        ("expression",),
        "variable",
        parameter_values=True,
    ),
    "simplify": _Texts(("expression",), ("expression",)),
    "expand": _Texts(("expression", "variable"), ("expression",), "variable"),
    "factor": _Texts(("expression",), ("expression",)),
    "solve": _Texts(("equation", "variable", "interval"), ("equation", "interval"), "variable", parameter_values=True),
    "solve_system_of_equations": _Texts(("equations",), ("equations",), system=True),
    "solve_numeric": _Texts(
        ("equations", "variables", "initial_guesses", "tolerance", "max_iterations"),
        ("equations",),
        "variables",
        system=True,
    ),
    "check_steps": _Texts(("steps", "given"), ("steps", "given")),
    "taylor_polynomial": _Texts(
        ("expression", "variable", "point", "order"), ("expression", "point"), "variable", parameter_values=True
    ),
}


def canvas_names(canvas: "Canvas", values_of: Sequence[str] = ()) -> CanvasNames:
    """The functions and points on the canvas now.

    A function or a point defined with parameters keeps them as letters, except the ones
    in values_of, which are written as their current values.
    """

    def text(expression: str) -> str:
        return str(compiled_expression.with_parameter_values(expression, values_of))

    functions: Dict[str, PlottedFunction] = {}
    for piecewise in canvas.get_drawables_by_class_name("PiecewiseFunction"):
        functions[piecewise.name] = PlottedFunction(None, getattr(piecewise, "function"))
    for function in canvas.get_drawables_by_class_name("Function"):
        functions[function.name] = plotted_function(
            text(getattr(function, "function_string")),
            getattr(function, "function"),
            getattr(function, "undefined_at", None) or (),
        )
    points = {point.name: _coordinates(point, text) for point in canvas.get_drawables_by_class_name("Point")}
    return CanvasNames(functions, points)


def _coordinates(point: Any, text: Callable[[str], str]) -> Optional[Tuple[str, str]]:
    """The point's coordinates as texts; None for one its construction does not place now.

    A point defined by parameters gives its definition, which says itself where it has no value.
    """
    x_definition, y_definition = getattr(point, "x_expression", None), getattr(point, "y_expression", None)
    if getattr(point, "undefined", False) and not x_definition and not y_definition:
        return None
    return _coordinate(point.x, x_definition, text), _coordinate(point.y, y_definition, text)


def _coordinate(value: float, definition: Optional[str], text: Callable[[str], str]) -> str:
    return text(definition) if definition else compiled_expression.plain_number_text(value)


def reading_canvas_names(canvas: "Canvas", tool_name: str, tool: Callable[..., Any]) -> Callable[..., Any]:
    """The tool with the names of drawings in its expressions replaced before it runs."""
    texts = _TOOLS[tool_name]

    def run(*args: Any, **kwargs: Any) -> Any:
        given = {**dict(zip(texts.parameters, args)), **kwargs}
        sliders = tuple(compiled_expression.parameter_values())
        letters = _letters(texts, given)
        if texts.system and not letters:
            choices = _system_values(canvas, texts, given, sliders)
        elif texts.system or texts.parameter_values:
            choices = [_Reading(tuple(name for name in sliders if name not in letters))]
        else:
            choices = [_Reading(()), _Reading(tuple(name for name in sliders if name not in letters))]
        first = _resolved(canvas, texts, given, choices[0].values_of)
        first_result = tool(**first)
        for reading in choices[1:]:
            if not (_is_error(first_result) or (reading.determined and _has_no_solution(first_result))):
                continue
            try:
                other = _resolved(canvas, texts, given, reading.values_of)
            except ValueError:
                continue  # unclear with these letters: the first answer stands
            if other == first:
                continue
            result = tool(**other)
            if not _is_error(result) and not _has_no_solution(result):
                return result
        if _has_no_solution(first_result) and not first_result.startswith("{"):
            return first_result + _values_note(canvas, texts, given, choices[0].values_of)
        return first_result

    return run


def _system_values(
    canvas: "Canvas", texts: _Texts, given: Mapping[str, Any], sliders: Tuple[str, ...]
) -> List[_Reading]:
    """The ways to read the sliders of a system, the best first.

    In y = f(x), y = m*x + b with sliders m and b the unknowns are x and y. The points on
    y = a*x^2 + b*x + c give three equations for a, b and c, and f(1) = 3, f(2) = 5 two for
    the parameters inside f. So a slider is an unknown where there are equations enough:
    first the sliders the equations name, then all of them (f(1) = 5, m = 3 gives the b of
    m*x + b).
    """
    if not sliders:
        return [_Reading(())]
    named = names_read([text for key in texts.read for text in given.get(key) or () if isinstance(text, str)])
    choices: List[_Reading] = []
    for values_of in (tuple(name for name in sliders if name not in named), ()):
        try:
            equations = _resolved(canvas, texts, given, values_of)[texts.read[0]]
        except ValueError:
            continue  # a letter of both f and its argument; the values below settle it
        unknowns = names_read([text for text in equations if isinstance(text, str)])
        if unknowns and len(unknowns) <= len(equations):
            choices.append(_Reading(values_of, determined=True))
    return choices + [_Reading(sliders), _Reading(())]


def _values_note(canvas: "Canvas", texts: _Texts, given: Mapping[str, Any], values_of: Sequence[str]) -> str:
    """Which slider values a "no solution" answer rests on; "" when it rests on none."""
    try:
        equations = _resolved(canvas, texts, given, ())[texts.read[0]]
    except ValueError:
        return ""
    if equations == given.get(texts.read[0]):
        return ""  # no drawing named, so no value was used
    read = names_read([text for text in equations if isinstance(text, str)])
    used = [f"{name} = {compiled_expression.parameter_value(name):g}" for name in values_of if name in read]
    return f" This is with the parameters at their current values: {', '.join(used)}." if used else ""


def _is_error(result: Any) -> bool:
    return isinstance(result, str) and result.startswith("Error")


def _has_no_solution(result: Any) -> bool:
    """Whether a system solver says that there is no solution, or found none."""
    return isinstance(result, str) and (result.startswith("No ") or '"solutions": []' in result)


def _resolved(canvas: "Canvas", texts: _Texts, given: Mapping[str, Any], values_of: Sequence[str]) -> Dict[str, Any]:
    """The arguments with every expression resolved; other arguments, and values that are
    not text, are kept as they are for the tool to judge.

    The parameters in values_of are written as their values, in the call itself and inside
    the functions and points it names; a call that names no drawing keeps its letters.
    """
    slots: List[Tuple[str, Optional[int]]] = []
    expressions: List[str] = []
    for key in texts.read:
        value = given.get(key)
        entries = list(enumerate(value)) if isinstance(value, (list, tuple)) else [(None, value)]
        for index, entry in entries:
            if isinstance(entry, str):
                slots.append((key, index))
                expressions.append(entry)
    resolved = dict(given)
    if not expressions:
        return resolved
    letters = _letters(texts, given)
    names = canvas_names(canvas)
    if values_of and names.name_drawings(expressions):
        names = canvas_names(canvas, values_of)
        expressions = [compiled_expression.with_parameter_values(text, values_of) for text in expressions]
    for (key, index), text in zip(slots, names.resolve(expressions, letters)):
        if index is None:
            resolved[key] = text
        else:
            entries_now = list(resolved[key])
            entries_now[index] = text
            resolved[key] = entries_now
    return resolved


def _letters(texts: _Texts, given: Mapping[str, Any]) -> Tuple[str, ...]:
    """The tool's variables, as given."""
    value = given.get(texts.variable) if texts.variable else None
    names = value if isinstance(value, (list, tuple)) else [value]
    return tuple(name.strip() for name in names if isinstance(name, str))


def _refuse_columns(canvas: "Canvas", expression: str) -> None:
    """
    Raises:
        ValueError: The expression reads a column of a dataset, as mean(heights.weight) does
    """
    datasets = canvas.get_drawables_by_class_name("Dataset")
    points = {point.name for point in canvas.get_drawables_by_class_name("Point")} if datasets else set()
    for dataset in datasets:
        column = rf"\b{re.escape(dataset.name)}\.[^\d\s]"
        if dataset.name in points:  # A.x is the point's then
            column = rf"\b{re.escape(dataset.name)}\.(?![xy]\b)[^\d\s]"
        if f"{dataset.name}." in expression and re.search(column, expression):
            raise ValueError(
                f"a column of the dataset '{dataset.name}' cannot stand in an expression; for its figures call "
                f"compute_descriptive_statistics with data {dataset.name}.column, for a value in each row compute_column"
            )


def evaluate_with_canvas_names(canvas: "Canvas", evaluate: Callable[..., Any]) -> Callable[..., Any]:
    """evaluate_expression reading f(3), 2*f(A.x) and A.x from the canvas.

    A letter given in variables wins over a parameter of the same name, also inside f; it is
    refused as a letter of f's argument then (f(3+h) with h given and (x-h)^2 plotted).
    """

    def run(expression: Any, variables: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Any:
        if not isinstance(expression, str):
            return evaluate(expression, variables, **kwargs)
        _refuse_columns(canvas, expression)
        values = dict(variables) if isinstance(variables, dict) else {}
        sliders = tuple(name for name in compiled_expression.parameter_values() if name not in values)
        (text,) = canvas_names(canvas, sliders).resolve([expression], tuple(values), values, numeric=True)
        return evaluate(text, variables, **kwargs)

    return run


__all__: Tuple[str, ...] = ("canvas_names", "evaluate_with_canvas_names", "reading_canvas_names")
