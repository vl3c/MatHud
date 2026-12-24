"""A table of data: named columns of cells kept as written.

A ``Table`` never changes. An edit gives a new table that shares the columns it did not touch,
and a column keeps what was worked out from its cells (its numbers, its figures), so editing one
cell of a table with 100,000 cells reads one column again and not the whole table.

Rows and columns count from 1 in everything a person or the model says, from 0 in this module.

Pure Python: no browser imports.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, TypeVar, Union

from utils.data.cell_numbers import DECIMAL_MARKS, POINT, given_number_text, is_code, is_missing_word, read_number

MAX_ROWS = 5000
MAX_COLUMNS = 50
MAX_CELLS = 100_000
MAX_CHARACTERS = 1_000_000

# A small table's rows are given to the model with its figures
MAX_LISTED_CELLS = 60
MAX_LISTED_CELL_CHARACTERS = 40
# The categories of a text column are counted for the model up to this many
MAX_LISTED_CATEGORIES = 8

Numbers = Tuple[Optional[float], ...]
_Category = TypeVar("_Category")  # constraints on it would stop Brython


class Column:
    """One column: its heading and its cells, one text per row."""

    def __init__(self, heading: str, cells: Sequence[str]) -> None:
        self.heading = heading
        self.cells: Tuple[str, ...] = tuple(cells)
        self._numbers: Dict[str, Optional[Numbers]] = {}
        self._figures: Dict[str, Dict[str, Any]] = {}

    def renamed(self, heading: str) -> "Column":
        column = Column(heading, self.cells)
        column._numbers = self._numbers
        return column

    def numbers(self, decimal: str) -> Optional[Numbers]:
        """The number in each cell, None for a missing one; None altogether for a column of text."""
        if decimal not in self._numbers:
            self._numbers[decimal] = self._read_numbers(decimal)
        return self._numbers[decimal]

    def _read_numbers(self, decimal: str) -> Optional[Numbers]:
        numbers: List[Optional[float]] = []
        found = False
        for cell in self.cells:
            number = read_number(cell, decimal) if cell else None
            if number is None:
                if cell and not is_missing_word(cell):
                    return None
            else:
                found = True
            numbers.append(number)
        return tuple(numbers) if found else None

    def is_missing(self, row: int, decimal: str) -> bool:
        """Whether a cell is empty, or says "no value" in a column of numbers."""
        numbers = self.numbers(decimal)
        return numbers[row] is None if numbers is not None else not self.cells[row]

    def cells_that_are_no_numbers(self, decimal: str, limit: int = 3) -> List[int]:
        """The first rows whose cells keep the column from being numbers."""
        rows: List[int] = []
        for row, cell in enumerate(self.cells):
            if cell and read_number(cell, decimal) is None and not is_missing_word(cell):
                rows.append(row)
                if len(rows) == limit:
                    break
        return rows

    def figures(self, decimal: str) -> Dict[str, Any]:
        """What the model is told about the column (plain JSON)."""
        if decimal not in self._figures:
            self._figures[decimal] = self._work_out_figures(decimal)
        return self._figures[decimal]

    def _work_out_figures(self, decimal: str) -> Dict[str, Any]:
        figures: Dict[str, Any] = {"name": self.heading}
        numbers = self.numbers(decimal)
        if numbers is not None:
            present = [number for number in numbers if number is not None]
            figures.update(kind="number", min=min(present), max=max(present), mean=mean_of(present))
            missing = len(numbers) - len(present)
        else:
            counts = category_counts(self.cells)
            missing = counts.pop("", 0)
            figures["kind"] = "text" if counts else "empty"
            if counts and len(counts) <= MAX_LISTED_CATEGORIES:
                figures["categories"] = {_shortened(text): count for text, count in counts.items()}
            elif counts:
                figures["distinct"] = len(counts)
        if missing:
            figures["missing"] = missing
        return figures


class Table:
    """Columns of equal length, and the decimal mark their numbers are written with."""

    def __init__(self, columns: Sequence[Column], decimal: str = POINT) -> None:
        """
        Raises:
            ValueError: No columns, columns of different lengths, or more than a table may hold
        """
        self.columns: Tuple[Column, ...] = tuple(columns)
        self.decimal = decimal if decimal in DECIMAL_MARKS else POINT
        if not self.columns:
            raise ValueError("a table needs at least one column")
        self.row_count = len(self.columns[0].cells)
        if any(len(column.cells) != self.row_count for column in self.columns):
            raise ValueError("the columns of a table must have the same number of rows")
        check_size(self.row_count, len(self.columns))
        self._text: Optional[str] = None
        # Whether what was drawn from the table is out of date (column_values.DataSource)
        self.comparisons: Dict[str, bool] = {}

    # ------------------------------------------------------------------
    # As text
    # ------------------------------------------------------------------
    @property
    def headings(self) -> List[str]:
        return [column.heading for column in self.columns]

    def rows(self, start: int = 0, end: Optional[int] = None) -> List[List[str]]:
        """The cells of some rows."""
        stop = self.row_count if end is None else min(end, self.row_count)
        return [[column.cells[row] for column in self.columns] for row in range(max(0, start), stop)]

    def value(self, row: int, column: int) -> Union[int, float, str, None]:
        """What a cell means: its number in a column of numbers, else its text; None when it is missing.

        Codes (010011) stay as written, so that no digit is lost where they are shown.
        """
        numbers = self.columns[column].numbers(self.decimal)
        if numbers is None:
            return self.columns[column].cells[row] or None
        if is_code(self.columns[column].cells[row]):
            return self.columns[column].cells[row]
        number = numbers[row]
        return int(number) if number is not None and number.is_integer() and abs(number) <= 2**53 else number

    def to_text(self) -> str:
        """The headings and rows, one line each, cells apart by tabs (cells hold neither)."""
        if self._text is None:
            lines = zip(*([column.heading, *column.cells] for column in self.columns))
            self._text = "\n".join(["\t".join(line) for line in lines])
        return self._text

    @staticmethod
    def from_text(text: str, decimal: str = POINT) -> "Table":
        """The table that ``to_text`` wrote.

        Raises:
            ValueError: Lines of different lengths, or a heading that is empty or there twice
        """
        lines = [line.split("\t") for line in text.split("\n")]
        width = len(lines[0])
        if any(len(line) != width for line in lines):
            raise ValueError("its rows have different numbers of cells")
        headings = lines[0]
        if headings != unique_headings(headings):
            raise ValueError("its columns do not have names of their own")
        return table_of(headings, lines[1:], decimal)

    # ------------------------------------------------------------------
    # Edits: each gives a new table
    # ------------------------------------------------------------------
    def with_decimal(self, decimal: str) -> "Table":
        return Table(self.columns, decimal)

    def with_cells(self, changes: Mapping[Tuple[int, int], str]) -> "Table":
        """The table with some cells replaced: {(row, column): text}."""
        columns = list(self.columns)
        for index in sorted({column for _, column in changes}):
            cells = list(columns[index].cells)
            for (row, column), text in changes.items():
                if column == index:
                    cells[row] = clean_cell(text)
            columns[index] = Column(columns[index].heading, cells)
        return Table(columns, self.decimal)

    def with_rows_added(self, rows: Sequence[Sequence[str]]) -> "Table":
        """The table with rows at its end; a short row leaves its last cells empty."""
        check_size(self.row_count + len(rows), len(self.columns))
        columns = []
        for index, column in enumerate(self.columns):
            added = [clean_cell(row[index]) if index < len(row) else "" for row in rows]
            columns.append(Column(column.heading, [*column.cells, *added]))
        return Table(columns, self.decimal)

    def with_block(self, row: int, column: int, block: Sequence[Sequence[str]]) -> "Table":
        """The table with a block of cells written over it from a place on, as a spreadsheet pastes them.

        Rows and columns are added where the block reaches over the end.
        """
        width = max([len(self.columns), *(column + len(cells) for cells in block)])
        height = max(self.row_count, row + len(block))
        check_size(height, width)
        headings = unique_headings([*self.headings, *([""] * (width - len(self.columns)))])
        rows = [cells + [""] * (width - len(cells)) for cells in self.rows()]
        rows += [[""] * width for _ in range(height - self.row_count)]
        for index, cells in enumerate(block, start=row):
            rows[index][column : column + len(cells)] = [clean_cell(cell) for cell in cells]
        return table_of(headings, rows, self.decimal)

    def without_rows(self, rows: Iterable[int]) -> "Table":
        dropped = set(rows)
        kept = [row for row in range(self.row_count) if row not in dropped]
        return self.with_only_rows(kept)

    def with_only_rows(self, rows: Sequence[int]) -> "Table":
        return Table([Column(c.heading, [c.cells[row] for row in rows]) for c in self.columns], self.decimal)

    def with_headings(self, new_headings: Mapping[int, str]) -> "Table":
        """The table with some columns renamed.

        Raises:
            ValueError: A name is empty, or two columns would share it
        """
        names = {index: clean_cell(heading) for index, heading in new_headings.items()}
        columns = [c.renamed(names[i]) if i in names else c for i, c in enumerate(self.columns)]
        for index, name in names.items():
            if not name:
                raise ValueError("a column needs a name")
            if name in [column.heading for i, column in enumerate(columns) if i != index]:
                raise ValueError(f"two columns cannot both be called '{name}'")
        return Table(columns, self.decimal)

    def without_columns(self, indexes: Iterable[int]) -> "Table":
        dropped = set(indexes)
        kept = [column for index, column in enumerate(self.columns) if index not in dropped]
        if not kept:
            raise ValueError("a table keeps at least one column; delete the dataset instead")
        return Table(kept, self.decimal)

    def with_column(self, heading: str, cells: Sequence[str]) -> "Table":
        """The table with a column replaced, or added at the end when none has the name."""
        name = clean_cell(heading)
        if not name:
            raise ValueError("a column needs a name")
        if name in self.headings:
            index = self.headings.index(name)
            columns = list(self.columns)
            columns[index] = Column(columns[index].heading, cells)
            return Table(columns, self.decimal)
        return Table([*self.columns, Column(name, cells)], self.decimal)

    # ------------------------------------------------------------------
    # For the model
    # ------------------------------------------------------------------
    def summary(self) -> Dict[str, Any]:
        """The size and each column's figures, and the rows of a small table (plain JSON)."""
        summary: Dict[str, Any] = {
            "rows": self.row_count,
            "columns": [column.figures(self.decimal) for column in self.columns],
        }
        if 0 < self.row_count * len(self.columns) <= MAX_LISTED_CELLS:
            summary["cells"] = [self._shown_values(row) for row in range(self.row_count)]
        if self.decimal != POINT:
            summary["decimal"] = self.decimal
        return summary

    def _shown_values(self, row: int) -> List[Optional[str]]:
        """The cells of a row as texts, so that no digit is rounded off on the way to the model."""
        values = [self.value(row, column) for column in range(len(self.columns))]
        return [given_number_text(v) if isinstance(v, (int, float)) else v and _shortened(v) for v in values]


def table_of(headings: Sequence[str], rows: Sequence[Sequence[str]], decimal: str = POINT) -> Table:
    """A table from its headings and rows of equal length."""
    check_size(len(rows), len(headings))
    cells: List[Sequence[str]] = [list(column) for column in zip(*rows)] if rows else [[] for _ in headings]
    return Table([Column(heading, column) for heading, column in zip(headings, cells)], decimal)


def check_size(rows: int, columns: int) -> None:
    """
    Raises:
        ValueError: More rows, columns or cells than a table may hold
    """
    if columns > MAX_COLUMNS:
        raise ValueError(f"the table has {columns} columns; at most {MAX_COLUMNS} are possible")
    if rows > MAX_ROWS:
        raise ValueError(f"the table has {rows} rows; at most {MAX_ROWS} are possible")
    if rows * columns > MAX_CELLS:
        raise ValueError(f"the table has {rows * columns} cells; at most {MAX_CELLS} are possible")


def clean_cell(text: Any) -> str:
    """A cell on one line without tabs, as ``Table.to_text`` needs it."""
    cell = str(text).strip()
    return " ".join(cell.split()) if "\t" in cell or "\n" in cell or "\r" in cell else cell


def unique_headings(headings: Sequence[str]) -> List[str]:
    """The headings, with names for the empty ones and a number after repeated ones; t and T are two names."""
    given = {heading for heading in headings if heading}
    used: set = set()
    names: List[str] = []
    for position, heading in enumerate(headings, start=1):
        base = heading or f"column_{position}"
        name, number = base, 2
        while name in used or (name != heading and name in given):
            name, number = f"{base}_{number}", number + 1
        used.add(name)
        names.append(name)
    return names


def category_counts(cells: Iterable[_Category]) -> Dict[_Category, int]:
    """How often each text (or pair of texts) is there."""
    counts: Dict[_Category, int] = {}
    for cell in cells:
        counts[cell] = counts.get(cell, 0) + 1
    return counts


def mean_of(numbers: Sequence[float]) -> float:
    try:
        return math.fsum(numbers) / len(numbers)
    except OverflowError:
        return math.fsum(number / len(numbers) for number in numbers)


def _shortened(text: str) -> str:
    limit = MAX_LISTED_CELL_CHARACTERS
    return text if len(text) <= limit else text[: limit - 3] + "..."
