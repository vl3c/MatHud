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

from utils.data.cell_numbers import COMMA, POINT, decimal_mark_of, is_missing_word, is_month_of_year, read_number
from utils.data.table import MAX_CHARACTERS, Column, Table, clean_cell, table_of, unique_headings

_DELIMITERS = ("\t", ";", ",")
_LINES_LOOKED_AT = 200
_NOTHING = ' \t;,"'
_MARKDOWN_RULE = re.compile(r"^(?=.*\|)\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")
_SEPARATOR_LINE = re.compile(r"^\"?sep=(.)\"?$", re.IGNORECASE)
_DEFAULT_HEADING = re.compile(r"^(?:x|y|values|column_\d+)$")
_SIGNS = "%$€£¥"
_MAX_TITLE_LINES = 5
_YEARS = (1800, 2100)

Rows = List[List[str]]


class ReadTable(NamedTuple):
    """A table and how its text was read.

    Attributes:
        table: The table.
        has_headings: The first row gave the names of the columns.
        guessed_number: A cell that could be read two ways (1,234), or None.
        title: A line above the headings that was left out, or "".
        unnamed: How many columns at the end got no name from the headings.
    """

    table: Table
    has_headings: bool
    guessed_number: Optional[str]
    title: str
    unnamed: int = 0


def read_table(text: str, comma_locale: bool = False, headings_first: bool = False) -> ReadTable:
    """The table in a text.

    Args:
        text: Lines of cells.
        comma_locale: The reader's language writes 1,5 for one and a half; settles whether the
            lines 1,2 and 3,4 without a heading are pairs or decimals.
        headings_first: The writer was asked for the column names on the first line, so it holds
            them if it has a word (Dose,5,10,20).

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
    decimal, guessed = decimal_mark_of(zip(*rows), default, when_both=POINT if delimiter == "," else COMMA)
    has_word = any(cell[:1].isalpha() and not is_missing_word(cell) for cell in rows[0])
    has_headings = (headings_first and has_word) or _starts_with_headings(rows, decimal)
    unnamed = 0
    if has_headings:
        unnamed = len(rows[0]) - max((index + 1 for index, cell in enumerate(rows[0]) if cell), default=0)
        headings, rows = unique_headings(rows[0]), rows[1:]
    else:
        headings = default_headings(rows, decimal)
    if delimiter == "," and guessed is not None and "," not in guessed:
        guessed = None  # 1.234 in a CSV file: three decimals, nothing to wonder about
    return ReadTable(table_of(headings, rows, decimal), has_headings, guessed, title, unnamed)


def read_block(text: str) -> Rows:
    """The cells in text copied from a spreadsheet, or a single one: the lines, and the tabs in them, set them apart."""
    lines = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if len(lines) > 1 and not lines[-1]:
        lines = lines[:-1]
    return _cells(lines, "\t")


def split_lines(text: str, comma_locale: bool = False) -> Rows:
    """The cells of every line as they stand, before any is left out or filled up."""
    return _split(text, comma_locale)[0]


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


def are_default_headings(headings: Sequence[str]) -> bool:
    """Whether nobody chose these names: x and y, values, column_3."""
    return all(_DEFAULT_HEADING.match(heading) for heading in headings)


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
    lines = [line for line in lines if not line.startswith("```")]
    while lines and not lines[0].strip(_NOTHING):
        lines = lines[1:]
    if not lines:
        return [], ""
    given = _SEPARATOR_LINE.match(lines[0].strip())
    if given:
        return _cells(lines[1:], given.group(1)), given.group(1)
    for index in range(1, min(len(lines), _MAX_TITLE_LINES + 2)):
        if "|" in lines[index - 1] and _MARKDOWN_RULE.match(lines[index]):
            titles = [[clean_cell(line)] for line in lines[: index - 1] if line.strip()]
            body = [lines[index - 1], *lines[index + 1 :]]
            return titles + [_markdown_cells(line) for line in body if line.strip()], "|"
    delimiter = _delimiter_of(lines, comma_locale)
    return _cells(lines, delimiter), delimiter


def _markdown_cells(line: str) -> List[str]:
    inside = line.strip()
    inside = inside[1:] if inside.startswith("|") else inside
    inside = inside[:-1] if inside.endswith("|") else inside
    return [clean_cell(cell) for cell in inside.split("|")]


def _delimiter_of(lines: List[str], comma_locale: bool) -> str:
    """The delimiter that gives most lines the same number of cells, two or more; "" for a single column."""
    looked_at = [line for line in lines[:_LINES_LOOKED_AT] if line.strip()]
    shares = [_share_of_usual_width(looked_at, delimiter) for delimiter in _DELIMITERS]
    if max(shares) < 0.5:
        return ""
    delimiter = _DELIMITERS[shares.index(max(shares))]
    return "" if delimiter == "," and _is_one_column(looked_at, comma_locale) else delimiter


def _share_of_usual_width(lines: List[str], delimiter: str) -> float:
    """The share of the lines that have the most common number of cells, of two or more."""
    widths = [len(row) for row in _cells(lines, delimiter) if any(row)]
    wide = [width for width in widths if width > 1]
    return max(wide.count(width) for width in set(wide)) / len(widths) if wide else 0.0


def _is_one_column(lines: List[str], comma_locale: bool) -> bool:
    """Whether the commas are inside the cells of a single column: 1,71 or 1,234,567 or Smith, John.

    Under a heading without a comma they are, when every line is one number, or texts with a
    space after the comma. Without a heading, lines such as 1,5 may be pairs, unless something
    speaks for numbers.
    """
    if any('"' in line for line in lines):
        return False
    lines = [line.strip() for line in lines]
    if _mark_of_numbers(lines[:1]) is not None:
        mark = _mark_of_numbers(lines)
        return mark is not None and _are_rather_numbers_than_pairs(lines, comma_locale and mark == COMMA)
    if "," in lines[0] or len(lines) < 2:
        return False
    return _mark_of_numbers(lines[1:]) is not None or _are_texts_with_commas(lines[1:])


def _mark_of_numbers(lines: Sequence[str]) -> Optional[str]:
    """The decimal mark with which every line is one number, or a word for a missing one."""
    marks: Tuple[str, ...] = (COMMA, POINT)
    for mark in marks:
        numbers = [read_number(line, mark) for line in lines]
        if any(number is not None for number in numbers):
            if all(n is not None or is_missing_word(line) for n, line in zip(numbers, lines)):
                return mark
    return None


def _are_rather_numbers_than_pairs(lines: Sequence[str], comma_locale: bool) -> bool:
    """Whether a line has no comma, a percent or currency sign, or parts such as in 12,05 and 1,234."""
    if comma_locale or any("," not in line or line[-1] in _SIGNS or line[0] in _SIGNS for line in lines):
        return True
    parts = [line.split(",") for line in lines]
    if any(len(line) == 2 and len(line[1]) > 1 and line[1].startswith("0") and line[1].isdigit() for line in parts):
        return True
    if any(len(line) == 2 and "." in line[1] for line in parts):  # 1,345.67
        return False
    if not all(len(part.split(".")[0]) == 3 for line in parts for part in line[1:]):
        return False
    # 1,234,567 beside 890,123 or 2,345.6 is a number; 1,120,130 over 2,125,135 are three columns
    return len({len(line) for line in parts}) > 1 or len(parts[0]) == 2 or any("." in line[-1] for line in parts)


def _are_texts_with_commas(lines: Sequence[str]) -> bool:
    cells = [cell for line in lines for cell in line.split(",")]
    spaced = all(cell.startswith(" ") for line in lines for cell in line.split(",")[1:])
    return spaced and all(read_number(cell, mark) is None for cell in cells for mark in (COMMA, POINT))


def _cells(lines: Sequence[str], delimiter: str) -> Rows:
    """The cells of each line, with quotes read as in CSV files (a quoted cell may hold line breaks)."""
    if not any('"' in line for line in lines):
        if not delimiter:
            return [[clean_cell(line)] for line in lines]
        if delimiter != "\t":
            lines = [line.replace("\t", " ") if "\t" in line else line for line in lines]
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
    width = max(len(row) for row in rows)
    if not any(len(row) == width and row[-1] for row in rows):
        width = max(max((i + 1 for i, cell in enumerate(row) if cell), default=0) for row in rows)
    return [(row + [""] * (width - len(row)))[:width] for row in rows]


# ----------------------------------------------------------------------
# Headings
# ----------------------------------------------------------------------
def _without_title(rows: Rows) -> Tuple[str, Rows]:
    """The lines above the headings that fill only their first cell, and the rows below them."""
    count = 0
    while count < min(len(rows), _MAX_TITLE_LINES) and _is_title(rows[count]):
        count += 1
    below = rows[count : count + 2]
    if not count or len(below) < 2 or any(sum(1 for cell in row if cell) < 2 for row in below):
        return "", rows
    if not (_starts_with_headings(rows[count:], POINT) or _starts_with_headings(rows[count:], COMMA)):
        return "", rows  # Name, over Ann,5 and Bob,6: a heading beside an empty one
    return "; ".join([row[0] for row in rows[:count]]), rows[count:]


def _is_title(row: Sequence[str]) -> bool:
    if len(row) < 2 or not row[0] or any(row[1:]):
        return False
    return read_number(row[0], POINT) is None and read_number(row[0], COMMA) is None


def _starts_with_headings(rows: Rows, decimal: str) -> bool:
    if len(rows) < 2:
        return False
    first = rows[0]
    numbers = [read_number(cell, decimal) for cell in first]
    if any(number is not None for number in numbers):
        return _are_counted_after_a_label(rows, numbers, decimal) or _has_words_over_numbers(rows, numbers, decimal)
    if any(read_number(cell, decimal) is not None for row in rows[1:] for cell in row):
        return True
    # Only text: a first row whose text comes again below is one of the data
    return not any(cell and cell in [row[index] for row in rows[1:]] for index, cell in enumerate(first))


def _are_counted_after_a_label(rows: Rows, numbers: Sequence[Optional[float]], decimal: str) -> bool:
    """Years, months or steps after a text, as the headings of a table by year, month or dose.

    2019, 2020, 2021 are headings; other years (2020 alone, 2010 and 2020, falling ones) are when
    the cells below them are not all years too, 01.2024 and 02.2024 when those are no months, and
    1, 2, 3 or 0, 10, 20 always.
    """
    places = [index for index, number in enumerate(numbers) if number is not None]
    values = [number for number in numbers if number is not None]
    if places[0] == 0 or places != list(range(places[0], places[0] + len(places))):
        return False
    below = [row[place] for row in rows[1:] for place in places]
    if all(is_month_of_year(rows[0][place]) for place in places):
        return not any(is_month_of_year(cell) for cell in below)
    steps = [later - earlier for earlier, later in zip(values, values[1:])]
    if all(_is_year(value) for value in values):
        if steps and all(step == 1 for step in steps):
            return True
        if not (all(step > 0 for step in steps) or all(step < 0 for step in steps)):
            return False
        numbers_below = [read_number(cell, decimal) for cell in below]
        return any(number is not None and not _is_year(number) for number in numbers_below)
    return len(steps) > 1 and values[0] in (0, 1) and steps[0] > 0 and all(step == steps[0] for step in steps)


def _is_year(number: float) -> bool:
    return number.is_integer() and _YEARS[0] <= number <= _YEARS[1]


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
