"""Reading a table from text: a CSV file, cells copied from a spreadsheet, or rows a model typed.

The text does not say how it is meant, so ``read_table`` decides from the evidence in it and
says what it decided (``ReadTable``), for the answer to repeat:

- What sets cells apart: a tab, else ``;``, else ``,``; also the bars of a Markdown table.
- The decimal mark, one for the whole table (``cell_numbers.decimal_mark_of``). Without
  evidence it is a comma after ``;``, as European spreadsheets write, and a point otherwise.
- Whether the first row holds the headings.

Cells are kept as written. Pure Python: no browser imports.
"""

from __future__ import annotations

import re
from typing import List, NamedTuple, Optional, Sequence, Tuple

from utils.data.cell_numbers import COMMA, POINT, decimal_mark_of, is_missing_word, read_number
from utils.data.table import MAX_CHARACTERS, Column, Table, clean_cell, table_of, unique_headings

_DELIMITERS = ("\t", ";", ",")
_LINES_LOOKED_AT = 200
_NOTHING = ' \t;,"'
_MARKDOWN_RULE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_SEPARATOR_LINE = re.compile(r"^\"?sep=(.)\"?$", re.IGNORECASE)
_NUMBER_WITH_COMMA = re.compile(r"^[-+]?\d+,(\d+)$")
_WHOLE = re.compile(r"^[-+]?\d+$")
_YEARS = (1000, 2999)

Rows = List[List[str]]


class ReadTable(NamedTuple):
    """A table and how its text was read.

    Attributes:
        table: The table.
        has_headings: The first row gave the names of the columns.
        guessed_number: A cell that could be read two ways (1,234), or None.
        title: A line above the headings that was left out, or "".
    """

    table: Table
    has_headings: bool
    guessed_number: Optional[str]
    title: str


def read_table(text: str, comma_locale: bool = False) -> ReadTable:
    """The table in a text.

    Args:
        text: Lines of cells.
        comma_locale: The reader's language writes 1,5 for one and a half; settles whether the
            lines 1,2 and 3,4 without a heading are pairs or decimals.

    Raises:
        ValueError: No cells, or more than a table may hold
    """
    if len(text) > MAX_CHARACTERS:
        raise ValueError(f"the table has {len(text)} characters; at most {MAX_CHARACTERS} are possible")
    rows, delimiter = _split(text, comma_locale)
    rows = _trimmed(rows)
    if not rows:
        raise ValueError("there are no rows in it")
    title, rows = _without_title(rows)
    default = COMMA if delimiter == ";" else POINT
    decimal, guessed = decimal_mark_of((cell for row in rows for cell in row), default)
    has_headings = _starts_with_headings(rows, decimal)
    if has_headings:
        headings, rows = unique_headings(rows[0]), rows[1:]
    else:
        headings = default_headings(rows, decimal)
    if delimiter == "," and guessed is not None and "," not in guessed:
        guessed = None  # 1.234 in a CSV file: three decimals, nothing to wonder about
    return ReadTable(table_of(headings, rows, decimal), has_headings, guessed, title)


def with_first_row_as_headings(table: Table) -> Table:
    """The table with its first row turned into the names of the columns.

    Raises:
        ValueError: There is no row to use
    """
    if not table.row_count:
        raise ValueError("the table has no rows")
    first = table.rows(0, 1)[0]
    return table_of(unique_headings(first), table.rows(1), table.decimal)


def with_headings_as_first_row(table: Table) -> Table:
    """The table with the names of its columns turned into its first row."""
    rows = [table.headings, *table.rows()]
    return table_of(default_headings(rows, table.decimal), rows, table.decimal)


def default_headings(rows: Sequence[Sequence[str]], decimal: str) -> List[str]:
    """Names for columns that came without: values, x and y, or column_1 and so on."""
    width = len(rows[0])
    if width == 1:
        return ["values"]
    if width == 2 and all(_are_numbers([row[index] for row in rows], decimal) for index in range(width)):
        return ["x", "y"]
    return [f"column_{position}" for position in range(1, width + 1)]


# ----------------------------------------------------------------------
# Lines and cells
# ----------------------------------------------------------------------
def _split(text: str, comma_locale: bool) -> Tuple[Rows, str]:
    """The rows of cells, and what set them apart ("" for a single column)."""
    lines = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    while lines and not lines[0].strip(_NOTHING):
        lines = lines[1:]
    if not lines:
        return [], ""
    given = _SEPARATOR_LINE.match(lines[0].strip())
    if given:
        return _cells(lines[1:], given.group(1)), given.group(1)
    if len(lines) > 1 and "|" in lines[0] and _MARKDOWN_RULE.match(lines[1]):
        return [_markdown_cells(line) for line in [lines[0], *lines[2:]] if line.strip()], "|"
    delimiter = _delimiter_of(lines, comma_locale)
    return _cells(lines, delimiter), delimiter


def _markdown_cells(line: str) -> List[str]:
    return [clean_cell(cell) for cell in line.strip().strip("|").split("|")]


def _delimiter_of(lines: List[str], comma_locale: bool) -> str:
    """The first delimiter that gives most lines the same number of cells, two or more."""
    looked_at = [line for line in lines[:_LINES_LOOKED_AT] if line.strip()]
    for delimiter in _DELIMITERS:
        widths = [len(row) for row in _cells(looked_at, delimiter) if any(row)]
        wide = [width for width in widths if width > 1]
        if not wide or len(wide) * 2 < len(widths):
            continue
        usual = max(set(wide), key=wide.count)
        if wide.count(usual) * 2 < len(widths):
            continue
        if delimiter == "," and _are_decimal_commas(looked_at, comma_locale):
            return ""
        return delimiter
    return ""


def _are_decimal_commas(lines: List[str], comma_locale: bool) -> bool:
    """Whether the commas are inside numbers, so that the lines are one column.

    Under a heading without a comma they are. Without a heading the lines may be pairs, unless
    the reader writes decimal commas or the parts look like 12,05 or 1,234.
    """
    first_is_number = bool(_NUMBER_WITH_COMMA.match(lines[0].strip()) or _WHOLE.match(lines[0].strip()))
    body = [line.strip() for line in (lines if first_is_number else lines[1:])]
    matches = [_NUMBER_WITH_COMMA.match(line) for line in body]
    if not body or any(match is None and not _WHOLE.match(line) for match, line in zip(matches, body)):
        return False
    if not first_is_number:
        return "," not in lines[0]
    decimals = [match.group(1) for match in matches if match]
    if comma_locale or len(decimals) < len(body):
        return True
    return any(len(part) > 1 and part.startswith("0") for part in decimals) or all(len(p) == 3 for p in decimals)


def _cells(lines: Sequence[str], delimiter: str) -> Rows:
    """The cells of each line, with quotes read as in CSV files (a quoted cell may hold line breaks)."""
    if not any('"' in line for line in lines):
        if not delimiter:
            return [[clean_cell(line)] for line in lines]
        return [[cell.strip() for cell in line.split(delimiter)] for line in lines]
    rows = _quoted_cells(lines, delimiter)
    if rows is None:  # a quote that is never closed, as in 5" pipe
        return [[clean_cell(cell) for cell in (line.split(delimiter) if delimiter else [line])] for line in lines]
    return rows


def _quoted_cells(lines: Sequence[str], delimiter: str) -> Optional[Rows]:
    rows: Rows = []
    row: List[str] = []
    open_parts: List[str] = []  # the pieces of a quoted cell that goes on, with what stood between
    open_quotes = 0
    for line in lines:
        parts = line.split(delimiter) if delimiter else [line]
        for index, part in enumerate(parts):
            if open_parts:
                open_parts += [delimiter if index else "\n", part]
                open_quotes += part.count('"')
            elif part.lstrip().startswith('"'):
                open_parts, open_quotes = [part], part.count('"')
            else:
                row.append(clean_cell(part))
                continue
            if open_quotes % 2 == 0:
                row.append(_unquoted("".join(open_parts)))
                open_parts = []
        if not open_parts:
            rows.append(row)
            row = []
    return None if open_parts else rows


def _unquoted(cell: str) -> str:
    text = cell.strip()
    if len(text) >= 2 and text.endswith('"'):
        text = text[1:-1]
    unquoted: str = clean_cell(text.replace('""', '"'))
    return unquoted


def _trimmed(rows: Rows) -> Rows:
    """The rows, equally long, without empty ones around them and without empty columns at the end."""
    filled = [index for index, row in enumerate(rows) if any(row)]
    if not filled:
        return []
    rows = rows[: filled[-1] + 1]
    if max(len(row) for row in rows) > 1:
        rows = [row for row in rows if any(row)]  # a blank line; in a single column it is an empty cell
    width = max(max((i + 1 for i, cell in enumerate(row) if cell), default=0) for row in rows)
    return [(row + [""] * (width - len(row)))[:width] for row in rows]


# ----------------------------------------------------------------------
# Headings
# ----------------------------------------------------------------------
def _without_title(rows: Rows) -> Tuple[str, Rows]:
    """A line above the headings that fills only its first cell, and the rows below it."""
    if len(rows) < 3 or len(rows[0]) < 2 or any(rows[0][1:]):
        return "", rows
    if sum(1 for cell in rows[1] if cell) < 2 or not all(sum(1 for c in row if c) > 1 for row in rows[1:3]):
        return "", rows
    return rows[0][0], rows[1:]


def _starts_with_headings(rows: Rows, decimal: str) -> bool:
    if len(rows) < 2:
        return False
    first = rows[0]
    numbers = [read_number(cell, decimal) for cell in first]
    if any(number is not None for number in numbers):
        return _are_years_after_a_label(first, numbers) or _has_words_over_numbers(rows, numbers, decimal)
    if any(read_number(cell, decimal) is not None for row in rows[1:] for cell in row):
        return True
    # Only text: a first row whose text comes again below is one of the data
    return not any(cell and cell in [row[index] for row in rows[1:]] for index, cell in enumerate(first))


def _are_years_after_a_label(first: Sequence[str], numbers: Sequence[Optional[float]]) -> bool:
    """2019, 2020, 2021 after an empty cell or a text, as the headings of a table by year."""
    years = [number for number in numbers if number is not None]
    if numbers[0] is not None or len(years) < 2 or not all(_YEARS[0] <= year <= _YEARS[1] for year in years):
        return False
    start = numbers.index(years[0])
    in_a_row = list(numbers[start : start + len(years)]) == years
    return in_a_row and all(later - earlier == 1 for earlier, later in zip(years, years[1:]))


def _has_words_over_numbers(rows: Rows, numbers: Sequence[Optional[float]], decimal: str) -> bool:
    """name, age, 2020: whole numbers between headings, of which a word stands over a column of numbers."""
    if not all(number is None or number.is_integer() for number in numbers):
        return False
    for index, cell in enumerate(rows[0]):
        if cell and cell[0].isalpha() and not is_missing_word(cell):
            if _are_numbers([row[index] for row in rows[1:]], decimal):
                return True
    return False


def _are_numbers(cells: Sequence[str], decimal: str) -> bool:
    """Whether a column's filled cells are all numbers, as Column.numbers sees it."""
    return Column("", cells).numbers(decimal) is not None
