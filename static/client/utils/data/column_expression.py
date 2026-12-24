"""A new column worked out from others, row by row: weight / (Height (cm)/100)^2.

Columns are written by their headings, as they are or in quotes, and win over functions,
constants and sliders of the same name. ``mean(score)`` and the other figures of a whole column
are one number for all rows; with several arguments the same functions work across the row:
``max(first, second)``.

A row where a column has no value, or where the result is undefined, gets an empty cell.
"""

from __future__ import annotations

import math
import re
import statistics
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from expressions import compiled_expression
from expressions import expression_functions as ef
from utils.data.cell_numbers import POINT, number_text, read_number
from utils.data.name_match import listed, match_name, unquoted
from utils.data.row_filter import why_no_numbers
from utils.data.table import Table, mean_of

# Figures of a whole column, from its numbers
_FIGURES: Dict[str, Callable[[Sequence[float]], float]] = {
    "mean": mean_of,
    "median": statistics.median,
    "stdev": statistics.stdev,
    "pstdev": statistics.pstdev,
    "variance": statistics.variance,
    "pvariance": statistics.pvariance,
    "sum": math.fsum,
    "min": min,
    "max": max,
    "count": len,
}
# Those that take the values of a row as one list, as in mean([first, second])
_OF_A_LIST = frozenset(_FIGURES) - {"min", "max", "count"}
_ROW = "row"
_VARIABLE = "col{}_"
_NAME = re.compile(r"[^\W\d]\w*")
_NUMBER = r"(?<![\w.])\d+(?:\.\d*)?(?:[eE][-+]?\d+)?"
_SIGNS = re.compile(r"[-+*/^%=<>!|&()]")


class ComputedColumn(NamedTuple):
    """The cells of a computed column, how many rows got none for which reason, and the sliders it read."""

    cells: List[str]
    without_value: int
    undefined: int
    sliders: Dict[str, float] = {}


def compute_column(table: Table, expression: str) -> ComputedColumn:
    """The value of an expression in each row.

    Raises:
        ValueError: The expression cannot be read, or uses a column of text
    """
    text, used = _with_variables(expression, table)
    text = _with_figures(text, used, table)
    names = [_VARIABLE.format(index) for index in used]
    variables = [*names, _ROW] if not _is_heading(_ROW, table) else names
    compiled = _compiled(text, variables, expression, used, table)
    evaluate = compiled.bind(parameters=True)
    columns = [_numbers(table, index) for index in used if _VARIABLE.format(index) in compiled.variables_read]
    positions = [names.index(name) for name in compiled.variables_read if name in names]
    cells: List[str] = []
    without_value = undefined = 0
    problem = ""
    arguments: List[Optional[float]] = [0.0] * len(variables)
    for row in range(table.row_count):
        for position, numbers in zip(positions, columns):
            arguments[position] = numbers[row]
        if None in arguments:
            cells.append("")
            without_value += 1
            continue
        if len(variables) > len(names):
            arguments[-1] = float(row + 1)
        try:
            value = _evaluated(evaluate, arguments)
        except (ArithmeticError, ValueError, TypeError) as error:
            value, problem = math.nan, str(error)
        is_defined = math.isfinite(value)
        undefined += not is_defined
        cells.append(number_text(value, table.decimal) if is_defined else "")
    if undefined and undefined + without_value == table.row_count:
        raise ValueError(f"'{expression}' has no value in any row{f' ({problem})' if problem else ''}")
    sliders = {name: compiled_expression.parameter_values()[name] for name in compiled.parameter_names}
    return ComputedColumn(cells, without_value, undefined, sliders)


def _evaluated(evaluate: Callable[..., float], arguments: Sequence[Optional[float]]) -> float:
    """The value; factorials and the like take whole numbers only as int."""
    try:
        return evaluate(*arguments)
    except (TypeError, ValueError):
        if not all(argument is not None and argument.is_integer() for argument in arguments):
            raise
        return evaluate(*[int(argument) for argument in arguments if argument is not None])


# ----------------------------------------------------------------------
# Headings
# ----------------------------------------------------------------------
def _with_variables(expression: str, table: Table) -> Tuple[str, List[int]]:
    """The expression with a variable for each column it names, and the columns in that order."""
    headings = table.headings
    used: List[int] = []

    def variable(index: int) -> str:
        if index not in used:
            used.append(index)
        return _VARIABLE.format(index)

    def replaced(match: "re.Match[str]") -> str:
        text = match.group(0)
        if match.group("quoted") is not None:
            name = unquoted(text)
            index = match_name(name, headings)
            if index is None:
                raise ValueError(f"there is no column '{name}'; the columns are {listed(headings)}")
            return variable(index)
        if _is_call(match, expression):
            return text
        if match.group("heading") is not None:
            _check_is_meant(text, headings)
            return variable(headings.index(text))
        index = None if text[0].isdigit() or _is_known(text) else match_name(text, headings)
        return text if index is None else variable(index)

    return _pattern(headings).sub(replaced, expression), used


def _pattern(headings: Sequence[str]) -> "re.Pattern[str]":
    """Quoted names, then the headings as they are, longest first, then numbers (1E-3), then any other name."""
    whole = []
    for heading in sorted(headings, key=len, reverse=True):
        start = r"(?<![\w.])" if heading[0].isdigit() else ""  # after a digit, as in 2k, a name begins
        end = r"(?![\w.]*\w)" if heading[-1].isalnum() or heading[-1] == "_" else r"(?!\w)"  # Qty* in Qty*2
        whole.append(start + re.escape(heading) + end)
    return re.compile(
        r"(?P<quoted>\"[^\"]*\"|'[^']*'|`[^`]*`)|(?P<heading>" + "|".join(whole) + rf")|{_NUMBER}|{_NAME.pattern}"
    )


def _is_call(match: "re.Match[str]", expression: str) -> bool:
    """max(...) stays the function, though a column is called max."""
    name = match.group(0)
    return (name in ef.BY_NAME or name in _FIGURE_NAMES) and expression[match.end() :].lstrip().startswith("(")


def _is_known(name: str) -> bool:
    return name in ef.RESERVED_NAMES or compiled_expression.parameter_value(name) is not None


def _is_heading(name: str, table: Table) -> bool:
    return name in table.headings


def _check_is_meant(heading: str, headings: Sequence[str]) -> None:
    """Refuse a heading that reads as a number (2020) or as a sum of others (a-b), unless it is in quotes."""
    if read_number(heading, POINT) is not None:
        raise ValueError(
            f'{heading} is a number and also a column; write "{heading}" in quotes for the column, '
            f"or {heading}.0 for the number"
        )
    parts = _NAME.findall(heading) if _SIGNS.search(heading) else []
    if parts and all(part in headings or _is_known(part) for part in parts):
        raise ValueError(f'{heading} is a column and also a calculation; write "{heading}" in quotes for the column')


# ----------------------------------------------------------------------
# Figures of a column
# ----------------------------------------------------------------------
_FIGURE_ALIASES = {alias: name for alias, name in ef.CALL_ALIASES.items() if name in _FIGURES}
_FIGURE_ALIASES.update(avg="mean", average="mean")
_FIGURE_NAMES = [*_FIGURES, *_FIGURE_ALIASES]
_FIGURE_CALL = re.compile(r"(?<![\w.])(" + "|".join(_FIGURE_NAMES) + r")\s*\(")
_ONE_COLUMN = re.compile(r"^\s*col(\d+)_\s*$")


def _with_figures(text: str, used: Sequence[int], table: Table) -> str:
    """The expression with mean(column) and so on replaced by the number.

    Raises:
        ValueError: A figure of something that is not one column, which would be taken row by row
    """
    result = text
    position = 0
    while True:
        call = _FIGURE_CALL.search(result, position)
        if call is None:
            return result
        name = str(_FIGURE_ALIASES.get(call.group(1), call.group(1)))
        end = _closing(result, call.end())
        inside = result[call.end() : end]
        column = _ONE_COLUMN.match(inside)
        if column is not None:
            number = f"({compiled_expression.plain_number_text(_figure(name, int(column.group(1)), table))})"
            result = result[: call.start()] + number + result[end + 1 :]
            position = call.start() + len(number)
        elif name in _OF_A_LIST and inside.strip()[:1] == "[" and inside.strip()[-1:] == "]":
            position = call.end()
        elif _has_several_arguments(inside) and name != "count":
            opening, closing = ("([", "])") if name in _OF_A_LIST else ("(", ")")
            result = f"{result[: call.start()]}{name}{opening}{inside}{closing}{result[end + 1 :]}"
            position = call.start() + len(name) + len(opening)
        else:
            raise ValueError(
                f"{name}(...) takes one column as it is, or several values; "
                "compute the values as a column of their own first"
            )


def _closing(text: str, start: int) -> int:
    depth = 1
    for index in range(start, len(text)):
        depth += {"(": 1, ")": -1}.get(text[index], 0)
        if depth == 0:
            return index
    return len(text)


def _has_several_arguments(inside: str) -> bool:
    depth = 0
    for character in inside:
        depth += {"(": 1, "[": 1, ")": -1, "]": -1}.get(character, 0)
        if character == "," and depth == 0:
            return True
    return False


def _figure(name: str, index: int, table: Table) -> float:
    numbers = [number for number in _numbers(table, index) if number is not None]
    try:
        return float(_FIGURES[name](numbers))
    except (statistics.StatisticsError, ArithmeticError):
        raise ValueError(f"{name} of '{table.headings[index]}' cannot be worked out from {len(numbers)} value(s)")


# ----------------------------------------------------------------------
# Reading the rest
# ----------------------------------------------------------------------
def _numbers(table: Table, index: int) -> Tuple[Optional[float], ...]:
    numbers: Optional[Tuple[Optional[float], ...]] = table.columns[index].numbers(table.decimal)
    if numbers is None:
        raise ValueError(why_no_numbers(table.columns[index], table.decimal))
    return numbers


def _compiled(
    text: str, variables: Sequence[str], expression: str, used: Sequence[int], table: Table
) -> "compiled_expression.CompiledExpression":
    try:
        compiled = compiled_expression.compile_expression(text, variables)
    except ValueError as error:
        message = str(error)
        for index in used:
            message = message.replace(_VARIABLE.format(index), table.headings[index])
        raise ValueError(message)
    undefined = compiled.undefined_names
    if undefined:
        raise ValueError(
            f"'{expression}' reads {listed(undefined)}, which is no column, function or slider; "
            f"the columns are {listed(table.headings)}"
        )
    return compiled
