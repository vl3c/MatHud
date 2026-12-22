"""The math tools, reading names of drawings in their expressions, as FunctionRegistry binds them.

``reading_canvas_names(canvas, tool_name, tool)`` wraps a tool so that f(x+h) of a plotted
function f and A.x of a point A reach it as expressions (utils/canvas_names.py says how each
name is read and what is refused). A text without such names is passed on unchanged.

Parameters in a plotted function (a in a*x^2) stay letters for the symbolic tools, so
derive gives 2*a*x. The tools that need numbers (numeric_integrate, solve_numeric,
solve_system_of_equations, whose unknowns are all the letters) get their current values. A
tool that has no answer one way is asked the other way: cos(x) = a*x^2 has numeric roots
only, and f(1) = 3, f(2) = 5 are equations for the parameters of f.

No browser imports, so server-side pytest can import it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import compiled_expression
from utils.canvas_names import CanvasNames, PlottedFunction, names_read, plotted_function

if TYPE_CHECKING:
    from canvas import Canvas


class _Texts(NamedTuple):
    """How a tool takes its expressions.

    Attributes:
        parameters: The tool's parameter names in order.
        read: The parameters that hold an expression, an equation or a list of them.
        variable: The parameter naming the tool's variable, or a list of them.
        parameter_values: The tool needs numbers, so sliders are read at their values.
    """

    parameters: Tuple[str, ...]
    read: Tuple[str, ...]
    variable: Optional[str] = None
    parameter_values: bool = False


_TOOLS: Dict[str, _Texts] = {
    "derive": _Texts(("expression", "variable"), ("expression",), "variable"),
    "limit": _Texts(("expression", "variable", "value_to_approach"), ("expression", "value_to_approach"), "variable"),
    "integrate": _Texts(("expression", "variable", "lower_bound", "upper_bound"), ("expression",), "variable"),
    "numeric_integrate": _Texts(
        ("expression", "variable", "lower_bound", "upper_bound", "method", "steps"),
        ("expression",),
        "variable",
        parameter_values=True,
    ),
    "simplify": _Texts(("expression",), ("expression",)),
    "expand": _Texts(("expression", "variable"), ("expression",), "variable"),
    "factor": _Texts(("expression",), ("expression",)),
    "solve": _Texts(("equation", "variable", "interval"), ("equation", "interval"), "variable"),
    "solve_system_of_equations": _Texts(("equations",), ("equations",), parameter_values=True),
    "solve_numeric": _Texts(
        ("equations", "variables", "initial_guesses", "tolerance", "max_iterations"),
        ("equations",),
        "variables",
        parameter_values=True,
    ),
    "check_steps": _Texts(("steps",), ("steps",)),
    "taylor_polynomial": _Texts(("expression", "variable", "point", "order"), ("expression", "point"), "variable"),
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
    points = {
        point.name: (
            _coordinate(getattr(point, "x"), getattr(point, "x_expression", None), text),
            _coordinate(getattr(point, "y"), getattr(point, "y_expression", None), text),
        )
        for point in canvas.get_drawables_by_class_name("Point")
    }
    return CanvasNames(functions, points)


def _coordinate(value: float, definition: Optional[str], text: Callable[[str], str]) -> str:
    return text(definition) if definition else compiled_expression.plain_number_text(value)


def reading_canvas_names(canvas: "Canvas", tool_name: str, tool: Callable[..., Any]) -> Callable[..., Any]:
    """The tool with the names of drawings in its expressions replaced before it runs."""
    texts = _TOOLS[tool_name]

    def run(*args: Any, **kwargs: Any) -> Any:
        given = {**dict(zip(texts.parameters, args)), **kwargs}
        resolved = _resolved(canvas, texts, given, texts.parameter_values)
        result = tool(**resolved)
        if resolved == given or not compiled_expression.has_parameters() or not _is_error(result):
            return result
        other = _resolved(canvas, texts, given, not texts.parameter_values)
        if other == resolved:
            return result
        other_result = tool(**other)
        return result if _is_error(other_result) else other_result

    return run


def _is_error(result: Any) -> bool:
    return isinstance(result, str) and result.startswith("Error")


def _resolved(canvas: "Canvas", texts: _Texts, given: Mapping[str, Any], with_values: bool) -> Dict[str, Any]:
    """The arguments with every expression resolved; other arguments, and values that are
    not text, are kept as they are for the tool to judge.

    with_values writes the parameters inside a function or point as their values, except
    those the call itself uses as letters: a letter means one thing in a call.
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
    names = canvas_names(canvas, _sliders_not_read(expressions, letters) if with_values else ())
    for (key, index), text in zip(slots, names.resolve(expressions, letters)):
        if index is None:
            resolved[key] = text
        else:
            entries_now = list(resolved[key])
            entries_now[index] = text
            resolved[key] = entries_now
    return resolved


def _sliders_not_read(expressions: Sequence[str], letters: Sequence[str]) -> Tuple[str, ...]:
    """The parameters that the call does not name itself."""
    read = names_read(expressions) | set(letters)
    return tuple(name for name in compiled_expression.parameter_values() if name not in read)


def _letters(texts: _Texts, given: Mapping[str, Any]) -> Tuple[str, ...]:
    """The tool's variables, as given."""
    value = given.get(texts.variable) if texts.variable else None
    names = value if isinstance(value, (list, tuple)) else [value]
    return tuple(name.strip() for name in names if isinstance(name, str))


def evaluate_with_canvas_names(canvas: "Canvas", evaluate: Callable[..., Any]) -> Callable[..., Any]:
    """evaluate_expression reading f(3), 2*f(A.x) and A.x from the canvas.

    A letter given in variables wins over a parameter of the same name, also inside f; it is
    refused as a letter of f's argument then (f(3+h) with h given and (x-h)^2 plotted).
    """

    def run(expression: Any, variables: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Any:
        if not isinstance(expression, str):
            return evaluate(expression, variables, **kwargs)
        values = dict(variables) if isinstance(variables, dict) else {}
        sliders = tuple(name for name in compiled_expression.parameter_values() if name not in values)
        (text,) = canvas_names(canvas, sliders).resolve([expression], tuple(values), values, numeric=True)
        return evaluate(text, variables, **kwargs)

    return run


__all__: Tuple[str, ...] = ("canvas_names", "evaluate_with_canvas_names", "reading_canvas_names")
