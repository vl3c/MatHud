"""A column of a dataset named in the argument of a tool: heights.weight where sex = F.

The dataset stands before the first dot, the column after it and conditions (row_filter.py)
after "where"; a dataset with one column needs no column name, and ``row`` is the row's number.
``count(survey.color)`` is how often each value of a column comes.

``read_reference`` finds the column and its rows, ``numbers_of`` and ``complete_rows`` give what
the tools compute with, and ``renamed_reference`` keeps a reference true when names change.

Pure Python: no browser imports.
"""

from __future__ import annotations

import re
from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple, Union

from utils.data.cell_numbers import POINT, is_code, read_number
from utils.data.name_match import column_index, listed, match_name, unquoted
from utils.data.row_filter import Condition, matching_rows, read_conditions, why_no_numbers, with_row_numbers
from utils.data.table import Column, Table, category_counts

SYNTAX = "a column is written dataset.column, such as heights.weight or heights.weight where sex = F"

_WHERE = re.compile(r"\s*\bwhere\s+", re.IGNORECASE)  # Brython finds nothing with (^|\s+) in front
_COUNT = re.compile(r"^count\s*\(", re.IGNORECASE)
_NAME_END = re.compile(r"[.\s]")
_PLAIN_NUMBER = re.compile(r"^-?\d+(\.\d+)?$")

Number = Union[int, float]


class Reference(NamedTuple):
    """A column and the rows of it that are meant."""

    dataset: str
    table: Table  # with a last column "row" when the reference names it
    column: int
    conditions: Tuple[Condition, ...]
    rows: Tuple[int, ...]
    is_count: bool = False

    @property
    def heading(self) -> str:
        heading: str = self.table.headings[self.column]
        return heading

    @property
    def text(self) -> str:
        """The reference as it is shown and kept."""
        return _written(self.dataset, self.table.headings, self.column, self.conditions, self.is_count)


def read_reference(text: str, tables: Mapping[str, Table]) -> Reference:
    """
    Raises:
        ValueError: The text is no reference, or names a dataset, column or category that is not there
    """
    wanted = _without_outer_quotes(text.strip())
    counted = _counted_text(wanted)
    if counted:
        return read_reference(counted, tables)._replace(is_count=True)
    name, rest, has_dot = _split_name(wanted, tables)
    given = tables[name]
    table = with_row_numbers(given, rest)
    column, where = _column_and_where(name, rest, table, has_dot)
    if where is None:
        return Reference(name, table, column, (), tuple(range(table.row_count)))
    where = _without_dataset(where, name)
    conditions = tuple(read_conditions(where, table.headings))
    rows = tuple(matching_rows(table, conditions))
    if not rows:
        raise ValueError(f"no row of '{name}' fits '{where}'")
    return Reference(name, table, column, conditions, rows)


def _without_outer_quotes(text: str) -> str:
    inner: str = unquoted(text)
    return text if inner == text or text[0] in inner else inner


def _counted_text(text: str) -> str:
    """What stands in count(...), with the conditions after it; "" for another text."""
    start = _COUNT.match(text)
    if start is None:
        return ""
    depth = 1
    for position in range(start.end(), len(text)):
        depth += {"(": 1, ")": -1}.get(text[position], 0)
        if depth == 0:
            after = text[position + 1 :].strip()
            is_whole = not after or _WHERE.match(after) is not None
            return f"{text[start.end() : position].strip()} {after}".strip() if is_whole else ""
    return ""


def _without_dataset(where: str, name: str) -> str:
    """The conditions with columns written as heights.sex named sex."""
    if where[: len(name) + 1].casefold() == f"{name}.".casefold():
        where = where[len(name) + 1 :]
    shortened: str = re.sub(rf"(\sand\s+){re.escape(name)}\.", r"\1", where, flags=re.IGNORECASE)
    return shortened


def _split_name(text: str, tables: Mapping[str, Table]) -> Tuple[str, str, bool]:
    """The dataset a reference starts with, the text after it, and whether a dot is between them."""
    names = list(tables)
    if not names:
        raise ValueError(f"'{_shown(text)}' is not a list of values, and there are no datasets yet; {SYNTAX}")
    end = _NAME_END.search(text)
    stop = end.start() if end is not None else len(text)
    index = match_name(unquoted(text[:stop]), names)
    rest = text[stop:].strip()
    has_dot = rest.startswith(".")
    if index is None or (rest and not has_dot and not _WHERE.match(rest)):
        raise ValueError(f"'{_shown(text)}' names no dataset; {SYNTAX}. The datasets are {listed(names)}")
    return names[index], rest[1:].strip() if has_dot else rest, has_dot


def _column_and_where(name: str, rest: str, table: Table, has_dot: bool) -> Tuple[int, Optional[str]]:
    """The column a reference names, and the conditions after it."""
    headings = table.headings
    if not has_dot:
        if len([heading for heading in headings if heading != "row"]) != 1:
            raise ValueError(f"'{name}' has several columns: {listed(headings)}; {SYNTAX}")
        start = _WHERE.match(rest)
        return 0, None if start is None else rest[start.end() :]
    whole = match_name(unquoted(rest), headings)
    if whole is not None:
        return whole, None
    splits = list(_WHERE.finditer(rest))
    for split in splits:
        index = match_name(unquoted(rest[: split.start()].strip()), headings)
        if index is not None:
            return index, rest[split.end() :]
    return column_index(rest[: splits[0].start()] if splits else rest, headings), None


def _shown(text: str, limit: int = 60) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


# ----------------------------------------------------------------------
# Values
# ----------------------------------------------------------------------
def check_same_rows(references: Sequence[Reference]) -> None:
    """
    Raises:
        ValueError: Values that belong together come from other datasets or rows
    """
    first = references[0]
    for other in references[1:]:
        if other.dataset != first.dataset:
            raise ValueError(
                f"'{first.text}' and '{other.text}' are in different datasets, so their rows do not belong together"
            )
        if other.rows != first.rows:
            raise ValueError(f"'{first.text}' and '{other.text}' name different rows; write the same where in both")


def complete_rows(references: Sequence[Reference]) -> List[int]:
    """The rows in which none of the columns misses a value.

    Raises:
        ValueError: The references name different rows, or no row has all values
    """
    check_same_rows(references)
    rows = list(references[0].rows)
    for reference in references:
        missing = _missing_rows(reference)
        rows = [row for row in rows if row not in missing]
    if not rows:
        texts = " and ".join(reference.text for reference in references)
        raise ValueError(f"there is no row with a value in {texts}")
    return rows


def _missing_rows(reference: Reference) -> Set[int]:
    column, decimal = reference.table.columns[reference.column], reference.table.decimal
    if column.numbers(decimal) is not None:
        return {row for row in reference.rows if column.is_missing(row, decimal)}
    # A condition may leave out the cells that are no numbers
    chosen = Column(column.heading, [column.cells[row] for row in reference.rows])
    return {row for index, row in enumerate(reference.rows) if chosen.is_missing(index, decimal)}


def numbers_of(reference: Reference, rows: Sequence[int]) -> List[Number]:
    """The numbers in some rows of the column.

    Raises:
        ValueError: The column holds other texts in these rows
    """
    column, decimal = reference.table.columns[reference.column], reference.table.decimal
    numbers = column.numbers(decimal)
    if numbers is None:
        chosen = Column(column.heading, [column.cells[row] for row in rows])
        numbers_there = chosen.numbers(decimal)
        if numbers_there is None:
            raise ValueError(f"{why_no_numbers(column, decimal)}, and numbers are needed here")
        return [_plain(number) for number in numbers_there if number is not None]
    return [_plain(number) for number in (numbers[row] for row in rows) if number is not None]


def texts_of(reference: Reference, rows: Sequence[int]) -> List[str]:
    """The cells as written."""
    cells = reference.table.columns[reference.column].cells
    return [cells[row] for row in rows]


def is_numeric(reference: Reference) -> bool:
    return reference.table.columns[reference.column].numbers(reference.table.decimal) is not None


def labels_of(reference: Reference, rows: Sequence[int]) -> List[str]:
    """The value in each row as a text; equal numbers (5 and 5.0) give the same one, codes stay as written."""
    column, decimal = reference.table.columns[reference.column], reference.table.decimal
    numbers = column.numbers(decimal)
    if numbers is None or any(is_code(column.cells[row]) for row in rows):
        return [column.cells[row] for row in rows]
    return [str(_plain(number)) for number in (numbers[row] for row in rows) if number is not None]


def counts_of(reference: Reference, rows: Sequence[int]) -> Dict[str, int]:
    """How often each value comes: numbers in their order, texts in the order they come first."""
    counts: Dict[str, int] = category_counts(labels_of(reference, rows))
    if not is_numeric(reference):
        return counts
    decimal = reference.table.decimal
    ordered = sorted(counts, key=lambda label: read_number(label, POINT) or read_number(label, decimal) or 0.0)
    return {label: counts[label] for label in ordered}


def _plain(number: float) -> Number:
    return int(number) if float(number).is_integer() and abs(number) <= 2**53 else number


# ----------------------------------------------------------------------
# Following new names
# ----------------------------------------------------------------------
def renamed_reference(text: str, old: Tuple[str, Table], new: Tuple[str, Table]) -> str:
    """The reference after its dataset or columns got other names; unchanged where a column is gone.

    A column that was only renamed, or left alone, keeps its very tuple of cells (``Column.renamed``).
    """
    (old_name, old_table), (new_name, new_table) = old, new
    try:
        reference = read_reference(text, {old_name: old_table})
    except ValueError:
        return text
    headings = list(reference.table.headings)
    for index, column in enumerate(old_table.columns):
        now = [other.heading for other in new_table.columns if other.cells is column.cells]
        if now and column.cells:
            headings[index] = now[0]
    return _written(new_name, headings, reference.column, reference.conditions, reference.is_count)


def _written(
    dataset: str, headings: Sequence[str], column: int, conditions: Sequence[Condition], is_count: bool
) -> str:
    text = f"{dataset}.{headings[column]}"
    if is_count:
        text = f"count({text})"
    if conditions:
        text += " where " + " and ".join(f"{headings[c.column]} {c.sign} {_value_text(c.value)}" for c in conditions)
    return text


def _value_text(value: str) -> str:
    if value and (_PLAIN_NUMBER.match(value) or value.isidentifier()):
        return value
    quote = "'" if '"' in value else '"'
    return f"{quote}{value}{quote}"
