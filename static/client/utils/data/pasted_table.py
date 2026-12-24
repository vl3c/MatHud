"""Telling a table from ordinary text that somebody pastes into a message.

``read_table`` finds some table in nearly any text, which is right when the person says that it
is one (a CSV file). Text pasted into the message box may as well be homework, code or a list, so
here it counts as a table only when it looks like one throughout: lines of equally many cells, at
least three rows, a column of numbers that is more than a count of the lines, and no line of prose
above or below. Text that is not taken is pasted as usual, so a doubt decides against the table.

Pure Python: no browser imports.
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

from utils.data.cell_numbers import read_number
from utils.data.table import Column, Table
from utils.data.table_text import ReadTable, read_table, split_lines

_FEWEST_ROWS = 3
_WORDS_OF_A_NAME = 3
_COUNT = re.compile(r"^\(?(\d+)[.):]?$")
_BRACKETS = (("(", ")"), ("[", "]"), ("{", "}"))


def table_in_pasted_text(text: str, comma_locale: bool = False) -> Optional[ReadTable]:
    """The table in a pasted text; None when it is rather text."""
    if not _has_equal_lines(text, comma_locale):
        return None
    try:
        read = read_table(text, comma_locale)
    except ValueError:
        return None
    table = read.table
    numeric = [column for column in table.columns if _count_of_numbers(column, table.decimal) >= _FEWEST_ROWS]
    if table.row_count < _FEWEST_ROWS or not numeric:
        return None
    if _is_numbered_list(read, numeric) or _is_code(table) or _ends_with_prose(table) or _starts_with_prose(table):
        return None
    return read


def _has_equal_lines(text: str, comma_locale: bool) -> bool:
    """Whether every line has as many cells as the others; spreadsheets fill up short lines with empty cells."""
    lengths = {len(cells) for cells in split_lines(text, comma_locale) if any(cells)}
    return len(lengths) == 1


def _count_of_numbers(column: Column, decimal: str) -> int:
    numbers = column.numbers(decimal)
    return 0 if numbers is None else sum(1 for number in numbers if number is not None)


def _is_numbered_list(read: ReadTable, numeric: Sequence[Column]) -> bool:
    """1. first, 2. second, 3. third; or code with its line numbers."""
    first = read.table.columns[0]
    if read.has_headings or len(read.table.columns) == 1 or any(column is not first for column in numeric):
        return False
    counts = [_COUNT.match(cell) for cell in first.cells]
    numbers = [int(count.group(1)) for count in counts if count is not None]
    return len(numbers) == len(counts) and all(b == a + 1 for a, b in zip(numbers, numbers[1:]))


def _is_code(table: Table) -> bool:
    """[1, 2, 3], rect(10, 20) or A = 1, 2: most lines hold a bracket cut apart, or an assignment."""
    cut = sum(1 for row in table.rows() if any(_is_cut_apart(cell) for cell in row) or "=" in row[0])
    return cut * 2 > table.row_count


def _is_cut_apart(cell: str) -> bool:
    return any(cell.count(opening) != cell.count(closing) for opening, closing in _BRACKETS)


def _starts_with_prose(table: Table) -> bool:
    """What is 2+2? above a list of numbers."""
    heading: str = table.headings[0]
    return len(table.columns) == 1 and (heading[-1:] in "?:.!" or len(heading.split()) > _WORDS_OF_A_NAME)


def _ends_with_prose(table: Table) -> bool:
    """A last line with words where the lines above it have numbers."""
    last = table.row_count - 1
    for column in table.columns:
        above = column.cells[:last]
        numbers = sum(1 for cell in above if cell and read_number(cell, table.decimal) is not None)
        is_text = bool(column.cells[last]) and read_number(column.cells[last], table.decimal) is None
        if is_text and " " in column.cells[last] and numbers * 2 > len(above):
            return True
    return False
