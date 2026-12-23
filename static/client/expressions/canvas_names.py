"""Names of drawings in expressions: f(3), f(x+h) of a plotted function f, A.x of a point A.

The symbolic tools (derive, solve, check_steps...) and evaluate_expression read their texts
through ``CanvasNames.resolve`` before anything else does, so they agree on what a name means:

- ``f(argument)`` with f plotted becomes f's expression with the argument in place of x, in
  parentheses. A piecewise function has no single expression: ``f(2)`` becomes its value
  where numbers will do (evaluate_expression) and is refused otherwise.
- ``A.x`` and ``A.y`` become the point's coordinates.
- What cannot be read one way is refused with a hint, never guessed: a call of a function
  that is not plotted (f(x), g(2), u(x)), a name that is both a plotted function and a letter
  of the expression, a formula that calls a plotted P like a product (A = P(1+r)^t), a
  parameter inside f that is also a letter of f's argument (the h of
  f(x+h) with (x-h)^2 plotted), f'(x), f^2(x), (f+g)(x), a function without its argument, a
  point that is not there.

Products written without "*" keep their meaning: x(x+2), a(b+1), h(a+b)/2 and, for a
parameter a, a(x) are left to the tools, which read them as products.

Pure Python (no browser imports), so server-side pytest imports it directly.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

from expressions import compiled_expression
import expressions.expression_functions as ef
from utils.cas.cas_text import find_closing_parenthesis, split_top_level_commas

_LETTERS = "A-Za-z_\u0370-\u03ff"
_SUPERSCRIPTS = "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺"
# A number (matched whole, so the f of 2f(x) starts a name and the e of 1e5 does not), π (so that
# the f of πf(x) does too) or a name
_TOKEN = re.compile(rf"(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|(π|[{_LETTERS}][{_LETTERS}0-9₀-₉]*)")
_PRIMES = re.compile(r"['′’]+")
_COORDINATE = re.compile(rf"(['′’]*)\.([xy])(?![{_LETTERS}0-9(])")
_CALL = re.compile(r"\s*\(")
# A power between a name and its "(": f^2(x), f^(-1)(x), f²(x)
_POWERED_CALL = re.compile(rf"\s*(?:\^\s*(?:-?\d+|\(\s*-?\d+\s*\))|[{_SUPERSCRIPTS}]+)\s*\(")
# (f+g)(x), (f∘g)(x): only names and operators in the first parentheses
_COMBINED_CALL = re.compile(rf"\(([{_LETTERS}0-9\s∘*/+-]+)\)\s*\(")
# f is always a function; g, h and their capitals are also quantities (g = 9.8, a height h)
_FUNCTION_NAME = re.compile(r"^f(?:\d+|_\d+|[₀-₉]+)?$")
_SHARED_NAME = re.compile(r"^[ghFGH](?:\d+|_\d+|[₀-₉]+)?$")
_NUMBER = re.compile(r"^-?\d+(?:\.\d*)?$")
# The variables functions are usually written in, next to the tool's own
_USUAL_VARIABLES = ("x", "t", "θ")
# Letters of whole numbers and of the plotted line: never taken for a function without argument
_PLAIN_LETTERS = frozenset(("k", "m", "n", "y"))
# The index of a sum: summation('k^2', 'k', 1, 5), summation(k^2, k, 1, n)
_SUM = re.compile(r"\b(?:summation|product)\s*\(")
_RELATION = re.compile(r"[<>=≤≥≠]+")
_HOLE_TOLERANCE = 1e-9

# Names an expression can only mean as a built-in; aliases such as tangent( may be a function's name
_BUILT_IN_NAMES = frozenset(ef.BY_NAME) | ef.RESERVED_NAMES | frozenset(("pi", "π"))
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

    def __init__(
        self, functions: Mapping[str, PlottedFunction], points: Mapping[str, Optional[Tuple[str, str]]]
    ) -> None:
        """functions by name, and each point's coordinates by name, as expression texts (None: it has none now)."""
        self._functions = {name: plotted for name, plotted in functions.items() if name not in _BUILT_IN_NAMES}
        # Plotted under the name of a built-in that is something else (sum = x + 3, but not sin = 2*sin(x)
        # nor log = log10(x))
        self._hidden = {
            name for name, plotted in functions.items() if name in _BUILT_IN_NAMES and not _is_built_in(name, plotted)
        }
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
        indices = _sum_indices(texts)
        if indices & set(self._functions):
            others = {name: self._functions[name] for name in self._functions if name not in indices}
            return CanvasNames(others, self._points).resolve(texts, letters, values, numeric)
        references = [self._references(text) for text in texts]
        parameters = set(compiled_expression.parameter_values())
        own = set(letters) | indices
        bare = {item.name for found in references for item in found if item.kind == "bare"}
        for text, found in zip(texts, references):
            self._refuse_combined_call(text)
            for item in found:
                if item.kind == "call":
                    self._check_call(text, item, own, parameters, bare, numeric)
                    if item.name in self._functions and not numeric:
                        self._refuse_product_like_call(text, item, references, texts, parameters)
        self._refuse_functions_without_argument(texts, references, own | parameters)
        return [self._replaced(text, values or {}, numeric, own) for text in texts]

    # ----- reading ------------------------------------------------------------------------

    def name_drawings(self, texts: Sequence[str]) -> bool:
        """Whether the texts call a plotted function or read a point's coordinate."""
        return any(
            item.kind == "coordinate" or (item.kind == "call" and item.name in self._functions)
            for text in texts
            for item in self._references(text)
        )

    def _references(self, text: str) -> List[_Reference]:
        """The names of the text in order, except the functions and constants every tool knows."""
        found: List[_Reference] = []
        for match in _TOKEN.finditer(text):
            name = match.group(1)
            if name is None or text[match.start() - 1 : match.start()] == ".":
                continue
            if name in self._hidden:
                self._refuse_hidden_function(text, name, match.end())
            if name in _KNOWN_NAMES and name not in self._functions:
                continue
            found.append(self._reference(text, name, match.start(), match.end()))
        return found

    def _reference(self, text: str, name: str, start: int, end: int) -> _Reference:
        coordinate = _COORDINATE.match(text, end)
        if coordinate is not None:
            return _Reference("coordinate", name + coordinate.group(1), start, coordinate.end(), coordinate.group(2))
        primes = _PRIMES.match(text, end)
        if primes is not None and _CALL.match(text, primes.end()) is not None:
            primed = name + "'" * len(primes.group(0))
            if primed in self._functions:  # plotted as f'
                return _Reference("call", primed, start, text.index("(", primes.end()))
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
            numeric: For evaluate_expression, which reads name(...) as a product only in the
                quoted term of a sum, 'k(k+1)' with the index 'k'.
        """
        name = item.name
        if name in self._functions:
            if name in own or name in parameters or name in bare:
                raise ValueError(
                    f"'{text}': {name} is a plotted function and also a letter here, so {name}(...) is ambiguous. "
                    f"Write {name}*(...) for a product, or use another letter next to the function {name}."
                )
            return
        if name in own or name in parameters or len(split_top_level_commas(self._argument(text, item))) > 1:
            return  # a(x+1) with a parameter a, x(x+1): a product; C(5, 2): the tool answers
        if name in bare and name != "f":
            read_as_function = self._argument(text, item) in (own | set(_USUAL_VARIABLES)) - {name}
        else:
            read_as_function = numeric or self._reads_as_function(text, item, own)
        if len(name) > 1 and not (_FUNCTION_NAME.match(name) or _SHARED_NAME.match(name)):
            return  # a word: the tool says which functions it knows
        if read_as_function:
            argument = self._argument(text, item)
            raise ValueError(
                f"'{text}': {name} is not a plotted function{self._plotted_list()}. Plot it first (draw_function "
                f"with name '{name}'), write its expression in place of {name}({argument}), or write "
                f"{name}*({argument}) for a product."
            )

    def _reads_as_function(self, text: str, item: _Reference, own: Set[str]) -> bool:
        """Whether name(...), with name neither plotted nor read as a letter, is a function's value.

        f(...) is; so is any letter called on a variable (u(x), v(t)), and g, h, F, G or H
        called on a number, on an expression in x, or as in g(a+k) - g(a). h(a+b)/2 is not.
        """
        argument = self._argument(text, item)
        if _FUNCTION_NAME.match(item.name) or (argument != item.name and argument in own | set(_USUAL_VARIABLES)):
            return True
        if not _SHARED_NAME.match(item.name):
            return False
        read = names_read([argument])
        if _NUMBER.match(argument) or "x" in read:
            return True
        others = [other for other in self._references(text) if other.kind == "call" and other.name == item.name]
        return any(self._argument(text, other) in read and self._argument(text, other) != argument for other in others)

    def _refuse_hidden_function(self, text: str, name: str, end: int) -> None:
        """Refuse sum(3) when a function named sum is plotted: the built-in would answer."""
        call = _CALL.match(text, end)
        if call is None:
            return
        argument = self._argument(text, _Reference("call", name, end, call.end() - 1))
        if len(split_top_level_commas(argument)) == 1 and not argument.startswith("["):
            raise ValueError(
                f"'{text}': {name} is a plotted function, but {name}(...) is also a built-in here. Plot it "
                f"under another name, or write its expression in place of {name}({argument})."
            )

    def _refuse_product_like_call(
        self,
        text: str,
        item: _Reference,
        references: Sequence[Sequence[_Reference]],
        texts: Sequence[str],
        parameters: Set[str],
    ) -> None:
        """Refuse P(1+r) of a plotted P where only other letters say what is meant.

        It is read as the function when one call of P in the texts can only be that: on a
        number, a coordinate, a parameter, one letter (P(r)) or an expression in x or t.
        f(...) always is.
        """
        name = item.name
        if _FUNCTION_NAME.match(name):
            return
        for other_text, found in zip(texts, references):
            for other in found:
                if other.kind == "call" and other.name == name:
                    argument = self._argument(other_text, other)
                    read = names_read([argument]) - parameters
                    if not read or argument in read or read & set(_USUAL_VARIABLES) or self.name_drawings([argument]):
                        return
        argument = self._argument(text, item)
        raise ValueError(
            f"'{text}': {name}({argument}) can be the plotted function {name} or a product. Write {name}*({argument}) "
            f"for the product, or the function's expression in place of {name}({argument})."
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

    def _refuse_functions_without_argument(
        self, texts: Sequence[str], references: Sequence[Sequence[_Reference]], letters: Set[str]
    ) -> None:
        """Refuse f, f = g, f = 2x+1 and f*g, where f and g can only be the plotted functions.

        A formula in other letters is one of quantities (f = 1/T, g = 9.8 next to
        d = g*t^2/2), and k, m, n and y are letters even when a function has that name.
        """
        functions = set(self._functions) - letters - _PLAIN_LETTERS
        quantities: Set[str] = set()
        bare = [item.name for found in references for item in found if item.kind == "bare"]
        suspects: List[Tuple[str, str]] = []
        for text, found in zip(texts, references):
            named = [item.name for item in found if item.kind == "bare" and item.name in functions]
            others = {item.name for item in found} - functions - {"x"}
            sides = [side.strip() for side in _RELATION.split(text)]
            if set(sides) <= functions | {"y"}:
                others = set()  # y = f
            alone = [name for name in named if name in sides]
            only_functions = len(sides) == 1 and "x" not in {item.name for item in found}
            if others or not (alone or only_functions):
                quantities.update(named)
            else:
                suspects.extend((name, text) for name in alone or named)
        for name, text in suspects:
            if name not in quantities and bare.count(name) == 1:  # R = 20x next to P = R - C: a quantity
                raise ValueError(
                    f"'{text}': {name} is a plotted function; write it with its argument, {name}(x). For a quantity "
                    f"named {name}, use another letter."
                )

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

    def _replaced(self, text: str, values: Mapping[str, Any], numeric: bool, own: Set[str]) -> str:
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
                replacement = self._call_value(text, item.name, argument, values, numeric, own)
            else:
                continue
            output.append(text[position : item.start])
            before = "".join(output).rstrip()
            if before.endswith("π") or (numeric and before.endswith(")")):
                output.append("*")  # πf(2); and f(2)g(1), as evaluate_expression reads no product after ")"
            output.append(replacement)
            position = end
        output.append(text[position:])
        return "".join(output)

    def _coordinate(self, text: str, item: _Reference) -> str:
        coordinates = self._points.get(item.name)
        if coordinates is None and item.name in self._points:
            raise ValueError(
                f"'{text}': {item.name} is not defined at the moment, so it is hidden and has no position."
            )
        if coordinates is None:
            names = ", ".join(sorted(self._points))
            known = f"points on the canvas: {names}" if names else "the canvas has no points"
            raise ValueError(f"'{text}': there is no point named {item.name} ({known}).")
        return f"({coordinates[0 if item.detail == 'x' else 1]})"

    def _call_value(
        self, text: str, name: str, argument: str, values: Mapping[str, Any], numeric: bool, own: Set[str]
    ) -> str:
        """The replacement of name(argument): the expression at the argument, or a value."""
        if not argument or len(split_top_level_commas(argument)) > 1:
            raise ValueError(f"'{text}': the plotted function {name} takes one argument, as in {name}(2).")
        plotted = self._functions[name]
        self._refuse_shared_parameter(text, name, argument, plotted, own)
        if numeric and argument in self._points and argument not in values:
            raise ValueError(f"'{text}': {argument} is a point; write {name}({argument}.x) for {name} at its x.")
        inner = self._replaced(argument, values, numeric, own)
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

    @staticmethod
    def _refuse_shared_parameter(text: str, name: str, argument: str, plotted: PlottedFunction, own: Set[str]) -> None:
        """Refuse f(x+h) when f's expression reads a parameter h: the two h would become one.

        They are the same parameter in an argument of parameters only, such as f(-b/(2a)),
        unless the letter is the tool's variable or h, the usual step, next to something else.
        """
        parameters = set(compiled_expression.parameter_values())
        read = names_read([argument])
        for letter in sorted(names_read([plotted.expression or ""]) & parameters & read):
            if read <= parameters and letter not in own and (letter != "h" or argument == "h"):
                continue
            raise ValueError(
                f"'{text}': {letter} is a parameter inside {name} and also a letter of {name}({argument}). Use another "
                f"letter in the argument (such as {_other_letter(letter)}), or write the expression of {name} out."
            )


def names_read(texts: Iterable[str]) -> Set[str]:
    """The names in the texts, called or not, except known functions and constants and points (A.x)."""
    names: Set[str] = set()
    for text in texts:
        for match in _TOKEN.finditer(text):
            name = match.group(1)
            if name is None or name in _KNOWN_NAMES or text[match.start() - 1 : match.start()] == ".":
                continue
            if _COORDINATE.match(text, match.end()) is None:
                names.add(name)
    return names


def _is_built_in(name: str, plotted: PlottedFunction) -> bool:
    """Whether a function plotted under a built-in's name is made of it (2*sin(x)) or equal to it (e^x as exp)."""
    if re.search(rf"\b{re.escape(name)}\(", plotted.expression or ""):
        return True
    try:
        built_in = compiled_expression.compile_expression(f"{name}(x)").bind()
        pairs = [(float(built_in(x)), float(plotted.value(x))) for x in (0.3, 0.7, 1.2)]
    except Exception:
        return False
    return all(math.isclose(ours, theirs, rel_tol=1e-9) for ours, theirs in pairs)


def _sum_indices(texts: Sequence[str]) -> Set[str]:
    """The index letters of the sums and products in the texts."""
    indices: Set[str] = set()
    for text in texts:
        for match in _SUM.finditer(text):
            closing = find_closing_parenthesis(text, match.end() - 1)
            arguments = split_top_level_commas(text[match.end() : closing]) if closing > 0 else []
            if len(arguments) == 4:
                indices.add(arguments[1].strip("'\" "))
    return indices


def _other_letter(letter: str) -> str:
    return "u" if letter == "t" else "t"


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


__all__: Tuple[str, ...] = ("CanvasNames", "PlottedFunction", "names_read", "plotted_function")
