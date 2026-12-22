"""Names of drawings in expressions: f(3), f(x+h) of a plotted function f, A.x of a point A.

The symbolic tools (derive, solve, check_steps...) and evaluate_expression read their texts
through ``CanvasNames.resolve`` before anything else does, so they agree on what a name means:

- ``f(argument)`` with f plotted becomes f's expression with the argument in place of x, in
  parentheses. A piecewise function has no single expression: ``f(2)`` becomes its value
  where numbers will do (evaluate_expression) and is refused otherwise.
- ``A.x`` and ``A.y`` become the point's coordinates.
- What cannot be read one way is refused with a hint, never guessed: a call of a function
  that is not plotted (f(x), g(2), u(x)), a name that is both a plotted function and a letter
  of the expression, f'(x), f^2(x), (f+g)(x), a function without its argument, a point that
  is not there.

Products written without "*" keep their meaning: x(x+2), a(b+1) and, for a parameter a, a(x)
are left to the tools, which read them as products.

Pure Python (no browser imports), so server-side pytest imports it directly.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

import compiled_expression
import expression_functions as ef
from utils.cas_text import find_closing_parenthesis, split_top_level_commas

_LETTERS = "A-Za-z_\u0370-\u03ff"
_SUPERSCRIPTS = "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺"
# A number (matched whole, so the f of 2f(x) starts a name and the e of 1e5 does not) or a name
_TOKEN = re.compile(rf"(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|([{_LETTERS}][{_LETTERS}0-9₀-₉]*)")
_PRIMES = re.compile(r"['′’]+")
_COORDINATE = re.compile(rf"(['′’]*)\.([xy])(?![{_LETTERS}0-9(])")
_CALL = re.compile(r"\s*\(")
# A power between a name and its "(": f^2(x), f^(-1)(x), f²(x)
_POWERED_CALL = re.compile(rf"\s*(?:\^\s*(?:-?\d+|\(\s*-?\d+\s*\))|[{_SUPERSCRIPTS}]+)\s*\(")
# (f+g)(x), (f∘g)(x): only names and operators in the first parentheses
_COMBINED_CALL = re.compile(rf"\(([{_LETTERS}0-9\s∘*/+-]+)\)\s*\(")
# The names people give functions: a call of one that is not plotted is never read as a product
_FUNCTION_NAME = re.compile(r"^[fghFGH](?:\d+|_\d+|[₀-₉]+)?$")
# The variables functions are usually written in, next to the tool's own
_USUAL_VARIABLES = ("x", "t", "θ")
_RELATION = re.compile(r"[<>=≤≥≠]+")
_HOLE_TOLERANCE = 1e-9

_KNOWN_NAMES = ef.ENGINE_FUNCTION_NAMES | ef.RESERVED_NAMES | frozenset(("pi", "π"))


class PlottedFunction(NamedTuple):
    """A plotted function as expressions read it.

    Attributes:
        expression: Its expression in x, or None for a piecewise function.
        value: x -> f(x), giving NaN or raising where f is undefined.
        holes: The x values it is declared undefined at.
    """

    expression: Optional[str]
    value: Callable[[float], Any]
    holes: Tuple[float, ...] = ()


class _Reference(NamedTuple):
    """One name in a text: kind is "call", "coordinate" or "bare"."""

    kind: str
    name: str
    start: int
    end: int
    detail: str = ""


class CanvasNames:
    """The plotted functions and points that expressions may name."""

    def __init__(self, functions: Mapping[str, PlottedFunction], points: Mapping[str, Tuple[str, str]]) -> None:
        """functions by name, and each point's coordinates by name, as expression texts."""
        self._functions = {name: plotted for name, plotted in functions.items() if name not in _KNOWN_NAMES}
        self._points = dict(points)

    def resolve(
        self,
        texts: Sequence[str],
        letters: Iterable[str] = (),
        values: Optional[Mapping[str, Any]] = None,
        numeric: bool = False,
    ) -> List[str]:
        """The texts of one tool call with the names of drawings replaced.

        Args:
            texts: The expressions or equations, read together: a letter of one is a letter
                of all.
            letters: Names that are letters here: the tool's variable and, for
                evaluate_expression, the variables it is given.
            values: The numbers of the variables, for an argument such as the x of f(x).
            numeric: Numbers will do, so a piecewise function is replaced by its value.

        Raises:
            ValueError: With a hint, for a name that cannot be read one way.
        """
        references = [self._references(text) for text in texts]
        parameters = set(compiled_expression.parameter_values())
        own = set(letters)
        bare = {item.name for found in references for item in found if item.kind == "bare"}
        for text, found in zip(texts, references):
            self._refuse_combined_call(text)
            for item in found:
                if item.kind == "call":
                    self._check_call(text, item, own, parameters, bare, numeric)
        self._refuse_lone_functions(texts, references, own | parameters)
        return [self._replaced(text, values or {}, numeric) for text in texts]

    # ----- reading ------------------------------------------------------------------------

    def _references(self, text: str) -> List[_Reference]:
        """The names of the text in order, except the functions and constants every tool knows."""
        found: List[_Reference] = []
        for match in _TOKEN.finditer(text):
            name = match.group(1)
            if name is None or name in _KNOWN_NAMES or text[match.start() - 1 : match.start()] == ".":
                continue
            found.append(self._reference(text, name, match.start(), match.end()))
        return found

    def _reference(self, text: str, name: str, start: int, end: int) -> _Reference:
        coordinate = _COORDINATE.match(text, end)
        if coordinate is not None:
            return _Reference("coordinate", name + coordinate.group(1), start, coordinate.end(), coordinate.group(2))
        primes = _PRIMES.match(text, end)
        if primes is not None and _CALL.match(text, primes.end()) is not None:
            raise ValueError(
                f"'{text}': {name}{primes.group(0)}(...) is not read as a derivative. Call derive with "
                f"expression '{name}(x)' first and use its result here."
            )
        powered = _POWERED_CALL.match(text, end)
        if powered is not None and name in self._functions:
            raise ValueError(
                f"'{text}': {name} is a plotted function, and a power between its name and '(' is ambiguous. "
                f"Write {name}(x)^2 for the square of its value; for its inverse solve {name}(x) = y for x."
            )
        call = _CALL.match(text, end)
        if call is not None:
            return _Reference("call", name, start, call.end() - 1)
        return _Reference("bare", name, start, end)

    # ----- refusals -----------------------------------------------------------------------

    def _check_call(
        self, text: str, item: _Reference, own: Set[str], parameters: Set[str], bare: Set[str], numeric: bool
    ) -> None:
        """Refuse name(...) where it can be a function's value or a product.

        Args:
            own: The tool's own letters.
            parameters: The names of the current parameters.
            bare: The names the texts read as letters.
            numeric: For evaluate_expression, which reads no name(...) as a product.
        """
        name = item.name
        if name in self._functions:
            if name in own or name in parameters or name in bare:
                raise ValueError(
                    f"'{text}': {name} is a plotted function and also a letter here, so {name}(...) is ambiguous. "
                    f"Write {name}*(...) for a product, or use another letter next to the function {name}."
                )
            return
        if name in own or name in parameters:
            return  # a(x+1) with a parameter a, x(x+1): a product
        argument = self._argument(text, item)
        of_variable = argument in own or argument in _USUAL_VARIABLES
        named_as_function = _FUNCTION_NAME.match(name) is not None and name not in bare
        if named_as_function or (len(name) == 1 and name != argument and (of_variable or numeric)):
            raise ValueError(
                f"'{text}': {name} is not a plotted function{self._plotted_list()}. Plot it first (draw_function "
                f"with name '{name}'), write its expression in place of {name}({argument}), or write "
                f"{name}*({argument}) for a product."
            )

    def _refuse_combined_call(self, text: str) -> None:
        for match in _COMBINED_CALL.finditer(text):
            before = text[: match.start()].rstrip()
            names = re.findall(rf"[{_LETTERS}][{_LETTERS}0-9]*", match.group(1))
            called = bool(before) and re.match(rf"[{_LETTERS}0-9]", before[-1]) is not None
            if called or len(names) < 2 or any(name not in self._functions for name in names):
                continue
            first, second = names[0], names[1]
            raise ValueError(
                f"'{text}': write {match.group(0)[:-1].strip()}(x) with each function's argument: "
                f"{first}(x) + {second}(x), {first}(x)*{second}(x) or, composed, {first}({second}(x))."
            )

    def _refuse_lone_functions(
        self, texts: Sequence[str], references: Sequence[Sequence[_Reference]], letters: Set[str]
    ) -> None:
        """Refuse a side that is only a plotted function's name (f, or f = g), unless the
        texts also use the name as a letter (g = 9.8 next to d = g*t^2/2)."""
        lone: Dict[str, str] = {}
        used: Set[str] = set(letters)
        for text, found in zip(texts, references):
            sides = [side.strip() for side in _RELATION.split(text)]
            for item in found:
                if item.kind == "bare" and item.name in self._functions:
                    if item.name in sides:
                        lone.setdefault(item.name, text)
                    else:
                        used.add(item.name)
        for name, text in lone.items():
            if name not in used:
                raise ValueError(f"'{text}': {name} is a plotted function; write it with its argument, {name}(x).")

    def _plotted_list(self) -> str:
        names = ", ".join(sorted(self._functions))
        return f" (plotted: {names})" if names else ""

    # ----- replacing ----------------------------------------------------------------------

    @staticmethod
    def _argument(text: str, item: _Reference) -> str:
        """What is between the parentheses of a call."""
        closing = find_closing_parenthesis(text, item.end)
        if closing < 0:
            raise ValueError(f"'{text}': the parenthesis after {item.name} is not closed.")
        return text[item.end + 1 : closing].strip()

    def _replaced(self, text: str, values: Mapping[str, Any], numeric: bool) -> str:
        output: List[str] = []
        position = 0
        for item in self._references(text):
            if item.start < position:
                continue  # inside an argument that is already replaced
            if item.kind == "coordinate":
                replacement, end = self._coordinate(text, item), item.end
            elif item.kind == "call" and item.name in self._functions:
                argument = self._argument(text, item)
                end = find_closing_parenthesis(text, item.end) + 1
                replacement = self._call_value(text, item.name, argument, values, numeric)
            else:
                continue
            output.append(text[position : item.start])
            output.append(replacement)
            position = end
        output.append(text[position:])
        return "".join(output)

    def _coordinate(self, text: str, item: _Reference) -> str:
        coordinates = self._points.get(item.name)
        if coordinates is None:
            names = ", ".join(sorted(self._points))
            known = f"points on the canvas: {names}" if names else "the canvas has no points"
            raise ValueError(f"'{text}': there is no point named {item.name} ({known}).")
        return f"({coordinates[0 if item.detail == 'x' else 1]})"

    def _call_value(self, text: str, name: str, argument: str, values: Mapping[str, Any], numeric: bool) -> str:
        """The replacement of name(argument): the expression at the argument, or a value."""
        if not argument or len(split_top_level_commas(argument)) > 1:
            raise ValueError(f"'{text}': the plotted function {name} takes one argument, as in {name}(2).")
        plotted = self._functions[name]
        inner = self._replaced(argument, values, numeric)
        number = _number(inner, values)
        if number is not None and any(abs(number - hole) <= _HOLE_TOLERANCE for hole in plotted.holes):
            raise ValueError(f"'{text}': {name} is undefined at x = {number:g}.")
        if plotted.expression is not None:
            return f"({compiled_expression.substitute_variable(plotted.expression, 'x', f'({inner})')})"
        if not numeric:
            raise ValueError(
                f"'{text}': {name} is a piecewise function, which has no single expression. Write the expression "
                f"of the piece you need in place of {name}({argument}), or get a value with evaluate_expression."
            )
        if number is None:
            raise ValueError(f"'{text}': the piecewise function {name} needs a number, as in {name}(2).")
        return f"({_piecewise_value(text, name, plotted, number)})"


def _number(text: str, values: Mapping[str, Any]) -> Optional[float]:
    """The text's value with the given variables and the parameters, or None when it has none."""
    try:
        names = tuple(values)
        function = compiled_expression.compile_expression(text, names).bind(parameters=True)
        value = float(function(*(values[name] for name in names)))
    except Exception:
        return None
    return value if math.isfinite(value) else None


def _piecewise_value(text: str, name: str, plotted: PlottedFunction, number: float) -> str:
    try:
        value = float(plotted.value(number))
    except Exception:
        value = math.nan
    if not math.isfinite(value):
        raise ValueError(f"'{text}': {name} is undefined at x = {number:g}.")
    return str(compiled_expression.plain_number_text(value))


def plotted_function(expression: str, value: Callable[[float], Any], holes: Sequence[float] = ()) -> PlottedFunction:
    """A PlottedFunction with its |x| bars written as abs(x), which nest where bars do not."""
    return PlottedFunction(ef.replace_absolute_bars(expression), value, tuple(holes))


__all__: Tuple[str, ...] = ("CanvasNames", "PlottedFunction", "plotted_function")
