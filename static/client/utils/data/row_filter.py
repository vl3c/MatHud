"""Choosing rows of a table by a condition: sex = F, or age >= 18 and city != "Cluj".

A condition is a column, one of = != < <= > >=, and a value; several are joined with "and".
Column names are found by the table's own headings, the longest first, so they may hold spaces
and signs. A value runs to the next "and" that starts another condition, so it may hold "and"
itself (country = Bosnia and Herzegovina), or stands in quotes.

``row`` is the row's number, unless a column is called so. A cell without a value never fits,
not even with !=; column = null finds those cells. Pure Python: no browser imports.
"""

from __future__ import annotations

import operator
import re
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from utils.data.cell_numbers import POINT, is_code, is_missing_word, read_number
from utils.data.name_match import column_index, listed, match_name, match_value
from utils.data.table import MAX_CELLS, MAX_COLUMNS, Column, Table, category_counts

SYNTAX = 'conditions are written: column = value, joined with and, such as age >= 18 and city != "Cluj"'

_OPERATORS: Dict[str, Callable[[Any, Any], bool]] = {
    "=": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}
_NO_VALUE = ("null", "none", "empty", "missing", "")
_OTHER_SIGNS = {"==": "=", "<>": "!=", "≠": "!=", "≤": "<=", "≥": ">="}
_SIGN = re.compile(r"\s*(<=|>=|!=|<>|==|=|<|>|≤|≥|≠)\s*")
_JOINED = re.compile(r"\s+(and|or)\s+|\s*(&&|&|\|\||\||,|;)\s*", re.IGNORECASE)
_BRACKETS = re.compile(r"\)\s+and\s+\(?|\s+and\s+\(", re.IGNORECASE)
_THOUSANDS = re.compile(r"^-?\d{1,3}\.\d{3}$")
_YEAR = re.compile(r"^\d{4}$")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}(-\d{2})?([T ]\d{2}:\d{2}(:\d{2})?)?$")


class Condition(NamedTuple):
    column: int
    sign: str
    value: str


def rows_where(table: Table, where: str) -> List[int]:
    """The rows (from 0) that fit every condition.

    Raises:
        ValueError: The text is not such conditions, or names a column or category that is not there
    """
    if not table.row_count:
        return []
    table = with_row_numbers(table, where)
    return matching_rows(table, read_conditions(where, table.headings))


def matching_rows(table: Table, conditions: Sequence[Condition]) -> List[int]:
    """
    Raises:
        ValueError: A condition names a category that is not there, or cannot be compared
    """
    rows = list(range(table.row_count))
    for condition in conditions if rows else ():
        fits = _test_of(table, condition)
        rows = [row for row in rows if fits(row)]
    return rows


def with_row_numbers(table: Table, where: str) -> Table:
    """The table with a column of row numbers when the text may name it and no column is called so."""
    if (
        "row" not in where.lower()
        or "row" in [h.casefold() for h in table.headings]
        or len(table.columns) >= MAX_COLUMNS
    ):
        return table
    if table.row_count * (len(table.columns) + 1) > MAX_CELLS:
        return table
    return table.with_column("row", [str(row + 1) for row in range(table.row_count)])


def read_conditions(where: str, headings: List[str]) -> List[Condition]:
    conditions: List[Condition] = []
    rest = where.strip()
    if rest.lower().startswith("where ") and _column_and_sign(rest, headings) is None:
        rest = rest[6:].strip()
    if rest.startswith("(") and not any(heading.startswith("(") for heading in headings):  # (age >= 18) and (sex = F)
        rest = _BRACKETS.sub(" and ", rest[1:]).strip()
        rest = rest[:-1] if rest.endswith(")") else rest
    while True:
        condition, rest = _next_condition(rest, headings)
        conditions.append(condition)
        if not rest:
            return conditions


def _next_condition(text: str, headings: List[str]) -> Tuple[Condition, str]:
    """The condition a text starts with, and the text after the "and" that follows it."""
    start = _column_and_sign(text, headings)
    if start is None:
        sign = _SIGN.search(text)
        if sign is not None and text[: sign.start()].strip():
            column_index(text[: sign.start()], headings)  # says which columns there are
        raise ValueError(f"'{text}' is not a condition; {SYNTAX}")
    column, sign_text, position = start
    value, end = _value(text, position, headings)
    if not value and text[position : position + 1] not in ("'", '"'):
        raise ValueError(f"'{text}' compares with nothing; {SYNTAX}; column = null for the rows without a value")
    return Condition(column, sign_text, value), text[end:]


def _column_and_sign(text: str, headings: List[str]) -> Optional[Tuple[int, str, int]]:
    """The column and the sign a text starts with, and where they end; None for another text."""
    for quote in "\"'`":
        close = text.find(quote, 1) if text.startswith(quote) else -1
        sign = _SIGN.match(text, close + 1) if close > 0 else None
        if sign is not None:
            return column_index(text[1:close], headings), _sign_of(sign), sign.end()
    for heading in sorted(headings, key=len, reverse=True):
        if text[: len(heading)].casefold() == heading.casefold():
            sign = _SIGN.match(text, len(heading))
            if sign is not None:
                index = match_name(text[: len(heading)], headings)
                return (headings.index(heading) if index is None else index), _sign_of(sign), sign.end()
    sign = _SIGN.search(text)
    index = match_name(text[: sign.start()].strip(), headings) if sign is not None else None
    return None if sign is None or index is None else (index, _sign_of(sign), sign.end())


def _sign_of(match: "re.Match[str]") -> str:
    return _OTHER_SIGNS.get(match.group(1), match.group(1))


def _value(text: str, start: int, headings: List[str]) -> Tuple[str, int]:
    """The value at a place of the text, and where the next condition starts (the end when none does)."""
    quote = text[start : start + 1]
    if quote and quote in "\"'":
        close = text.find(quote, start + 1)
        after = _JOINED.match(text, close + 1) if close > 0 else None
        if close > 0 and (after is not None or not text[close + 1 :].strip()):
            if after is None:
                return text[start + 1 : close], len(text)
            _check_joined_with_and(text, after)
            return text[start + 1 : close], after.end()
    for joined in _JOINED.finditer(text, start):
        if _column_and_sign(text[joined.end() :], headings) is not None:
            _check_joined_with_and(text, joined)
            return text[start : joined.start()].strip(), joined.end()
    _check_no_unknown_column(text, start, headings)
    return text[start:].strip(), len(text)


def _check_no_unknown_column(text: str, start: int, headings: List[str]) -> None:
    """Refuse "age > 18 and foo = 3" for its column, before "18 and foo = 3" is refused as a value."""
    sign = _SIGN.search(text, start)
    joined = [match for match in _JOINED.finditer(text, start) if sign is not None and match.end() <= sign.start()]
    if sign is not None and joined:
        column_index(text[joined[-1].end() : sign.start()], headings)


def _check_joined_with_and(text: str, joined: "re.Match[str]") -> None:
    word = (joined.group(1) or joined.group(2)).lower()
    if word in ("or", "|", "||"):
        raise ValueError(f"'{text}': 'or' is not possible here; use one condition per call, or 'and'")


# ----------------------------------------------------------------------
# Comparing
# ----------------------------------------------------------------------
def _test_of(table: Table, condition: Condition) -> Callable[[int], bool]:
    column = table.columns[condition.column]
    numbers = column.numbers(table.decimal)
    if condition.sign in ("=", "!=") and _means_no_value(condition.value, column, numbers is not None):
        wants_missing = condition.sign == "="
        return lambda row: column.is_missing(row, table.decimal) == wants_missing
    if condition.sign in ("=", "!=") and is_code(condition.value) and any(is_code(cell) for cell in column.cells):
        compare = _OPERATORS[condition.sign]
        return lambda row: bool(column.cells[row]) and compare(column.cells[row], condition.value)
    _check_is_no_column(condition, column, table)
    if numbers is not None:
        return _number_test(numbers, column, condition, table.decimal)
    if condition.sign in ("=", "!="):
        return _text_test(column, condition)
    return _date_test(column, condition, table.decimal)


def _check_is_no_column(condition: Condition, column: Column, table: Table) -> None:
    """Refuse weight > height, which would look for the word "height" in the column weight."""
    if condition.value in table.headings and condition.value not in column.cells:
        raise ValueError(
            f"'{condition.value}' is a column, and a column is compared with a value only; "
            "compute a column of the difference first, then compare that with 0"
        )


def _means_no_value(value: str, column: Column, is_numeric: bool) -> bool:
    """null, none, "" and the like, unless a column of text holds that very word."""
    if is_numeric and (value.lower() in _NO_VALUE or is_missing_word(value)):
        return True
    return not value or (value.lower() in _NO_VALUE and not any(cell.lower() == value.lower() for cell in column.cells))


def _number_test(numbers: Any, column: Column, condition: Condition, decimal: str) -> Callable[[int], bool]:
    if decimal != POINT and _THOUSANDS.match(condition.value) and any("." in cell for cell in column.cells):
        whole, part = condition.value.replace(".", ""), condition.value.replace(".", decimal)
        raise ValueError(f"'{condition.value}' may be {whole} or {part} in '{column.heading}'; write one of these")
    marks = (decimal, POINT) if "," in condition.value else (POINT, decimal)
    wanted = read_number(condition.value, marks[0])
    if wanted is None:
        wanted = read_number(condition.value, marks[1])
    if wanted is None:
        raise ValueError(f"'{column.heading}' holds numbers, and '{condition.value}' is none")
    compare = _OPERATORS[condition.sign]
    return lambda row: numbers[row] is not None and compare(numbers[row], wanted)


def _text_test(column: Column, condition: Condition) -> Callable[[int], bool]:
    categories = [text for text in category_counts(column.cells) if text]
    index = match_value(condition.value, categories)
    if index is None:
        raise ValueError(f"no cell of '{column.heading}' is '{condition.value}'; its values are {listed(categories)}")
    compare = _OPERATORS[condition.sign]
    wanted = categories[index]
    return lambda row: bool(column.cells[row]) and compare(column.cells[row], wanted)


def _date_test(column: Column, condition: Condition, decimal: str) -> Callable[[int], bool]:
    """Dates written 2024-05-31 compare as texts of the same length; other texts have no order."""
    size = len(condition.value)
    dates = [cell for cell in column.cells if cell]
    is_date = _YEAR.match(condition.value) or _ISO_DATE.match(condition.value)
    if not (dates and is_date and all(_ISO_DATE.match(text) and len(text) >= size for text in dates)):
        raise ValueError(f"{why_no_numbers(column, decimal)}, so {condition.sign} cannot be used with it")
    compare = _OPERATORS[condition.sign]
    return lambda row: bool(column.cells[row]) and compare(column.cells[row][:size], condition.value)


def why_no_numbers(column: Column, decimal: str) -> str:
    """Why a column is not one of numbers, naming the cells at fault when they are few."""
    rows = column.cells_that_are_no_numbers(decimal, limit=4)
    if not rows:
        return f"'{column.heading}' has no values"
    filled = sum(1 for cell in column.cells if cell)
    if len(rows) > 3 or len(rows) * 2 > filled:
        return f"'{column.heading}' holds text"
    cells = ", ".join(f"'{column.cells[row]}' in row {row + 1}" for row in rows)
    return f"'{column.heading}' is not a column of numbers because of {cells}"
