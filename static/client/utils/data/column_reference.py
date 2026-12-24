"""A column of a dataset named in the argument of a tool: heights.weight where sex = F.

The dataset stands before the first dot, the column after it and conditions (row_filter.py)
after "where"; a dataset with one column needs no column name, and ``row`` is the row's number.
``count(survey.color)`` is how often each value of a column comes.

``read_reference`` finds the column and its rows, ``complete`` leaves out the rows that miss a
value, ``numbers_of``, ``labels_of`` and ``counts_of`` give what the tools compute with, and
``renamed_reference`` keeps a reference true when names change.

Pure Python: no browser imports.
"""

from __future__ import annotations

import re
from typing import List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple, Union

from utils.data.cell_numbers import is_code
from utils.data.name_match import column_index, listed, match_name, unquoted
from utils.data.row_filter import Condition, matching_rows, read_conditions, why_no_numbers, with_row_numbers
from utils.data.table import Column, Table, category_counts

SYNTAX = "a column is written dataset.column, such as heights.weight or heights.weight where sex = F"

_WHERE = re.compile(r"\s*\bwhere\s+", re.IGNORECASE)  # Brython finds nothing with (^|\s+) in front
_COUNT = re.compile(r"^count\s*\(", re.IGNORECASE)
_NAME_END = re.compile(r"[.\s]")
_ARITHMETIC = re.compile(r"[+*/^<>=]|\s-\s|-\d")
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
    reference = _read_names(text, tables)
    rows = tuple(matching_rows(reference.table, reference.conditions))
    if reference.conditions and not rows:
        raise ValueError(f"no row fits '{reference.text}'")
    return reference._replace(rows=rows)


def _read_names(text: str, tables: Mapping[str, Table]) -> Reference:
    """The reference without its rows: the dataset, the column and the conditions it names."""
    wanted = _without_outer_quotes(text.strip())
    counted = _counted_text(wanted)
    if counted:
        return _read_names(counted, tables)._replace(is_count=True)
    name, rest, has_dot = _split_name(wanted, tables)
    table = with_row_numbers(tables[name], rest)
    column, where = _column_and_where(name, rest, table, has_dot)
    conditions = read_conditions(_without_dataset(where, name), table.headings) if where is not None else []
    return Reference(name, table, column, tuple(conditions), ())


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
    whole = _column_named(rest, headings)
    if whole is not None:
        return whole, None
    splits = list(_WHERE.finditer(rest))
    for split in splits:
        index = _column_named(rest[: split.start()].strip(), headings)
        if index is not None:
            return index, rest[split.end() :]
    column = rest[: splits[0].start()] if splits else rest
    if match_name(unquoted(column), headings) is not None:
        raise ValueError(f"'{_shown(column)}' is not the name of a column; work out a new column with compute_column")
    return column_index(column, headings), None


def _column_named(text: str, headings: Sequence[str]) -> Optional[int]:
    """The column with the name; none for x^2 or score - 1, whose signs would be passed over (x2, score1)."""
    index: Optional[int] = match_name(unquoted(text), headings)
    if index is None or set(_ARITHMETIC.findall(text)) - set(_ARITHMETIC.findall(headings[index])):
        return None
    return index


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


def complete(references: Sequence[Reference]) -> List[Reference]:
    """The references with only the rows in which none of their columns misses a value.

    Raises:
        ValueError: The references name different rows, or no row has all values
    """
    check_same_rows(references)
    rows, before = references[0].rows, -1
    while len(rows) != before:  # n/a is a missing value once the rows with other texts are gone
        before = len(rows)
        for reference in references:
            rows = _filled_rows(reference, rows)
    if not rows:
        texts = " and ".join(reference.text for reference in references)
        raise ValueError(f"there is no row with a value in {texts}")
    return [reference._replace(rows=rows) for reference in references]


def _filled_rows(reference: Reference, rows: Tuple[int, ...]) -> Tuple[int, ...]:
    numbers = _numbers(reference, rows)
    if numbers is not None:
        return tuple([row for row, number in zip(rows, numbers) if number is not None])
    cells = reference.table.columns[reference.column].cells
    return tuple([row for row in rows if cells[row]])


def _numbers(reference: Reference, rows: Sequence[int]) -> Optional[Sequence[Optional[float]]]:
    """The number in each of the rows, None for a missing one; None altogether when they hold other texts."""
    column, decimal = reference.table.columns[reference.column], reference.table.decimal
    numbers = column.numbers(decimal)
    if numbers is not None:
        return [numbers[row] for row in rows]
    if len(rows) == reference.table.row_count:
        return None
    chosen: Optional[Sequence[Optional[float]]] = Column("", [column.cells[row] for row in rows]).numbers(decimal)
    return chosen


def is_numeric(reference: Reference) -> bool:
    """Whether the rows meant hold numbers; a condition may leave out the cells that are none."""
    return _numbers(reference, reference.rows) is not None


def why_some_text(reference: Reference) -> str:
    """The cells that keep a column from being numbers when they are few, as mistyped ones are; "" for other text."""
    reason: str = why_no_numbers(reference.table.columns[reference.column], reference.table.decimal)
    return reason if " because of " in reason else ""


def numbers_of(reference: Reference) -> List[Number]:
    """The number in each row of a complete reference.

    Raises:
        ValueError: The column holds other texts in these rows
    """
    numbers = _numbers(reference, reference.rows)
    if numbers is None:
        column = reference.table.columns[reference.column]
        name = reference.dataset
        raise ValueError(
            f"{why_no_numbers(column, reference.table.decimal)}, and numbers are needed here; for bars and counts of "
            f"its values write count({name}.{column.heading}), for the rows in their order {name}.row"
        )
    return [_plain(number) for number in numbers if number is not None]


def texts_of(reference: Reference) -> List[str]:
    """The cells as written."""
    cells = reference.table.columns[reference.column].cells
    return [cells[row] for row in reference.rows]


def labels_of(reference: Reference) -> List[str]:
    """The value in each row as a text; equal numbers (5 and 5.0) give the same one, codes stay as written."""
    numbers, texts = _numbers(reference, reference.rows), texts_of(reference)
    if numbers is None or any(is_code(text) for text in texts):
        return texts
    return [str(_plain(number)) for number in numbers if number is not None]


def counts_of(reference: Reference) -> List[Tuple[str, int]]:
    """How often each value comes: numbers in their order, texts in the order they come first.

    Pairs and no dict: Brython puts keys such as "10" before the others.
    """
    labels = labels_of(reference)
    counts = category_counts(labels)
    seen: Set[str] = set()
    firsts: List[int] = []
    for position, label in enumerate(labels):
        if label not in seen:
            seen.add(label)
            firsts.append(position)
    numbers = _numbers(reference, reference.rows)
    if numbers is not None:
        firsts = [position for _, position in sorted([(numbers[position] or 0.0, position) for position in firsts])]
    return [(labels[position], counts[labels[position]]) for position in firsts]


def _plain(number: float) -> Number:
    return int(number) if float(number).is_integer() and abs(number) <= 2**53 else number


# ----------------------------------------------------------------------
# Following new names
# ----------------------------------------------------------------------
def renamed_reference(text: str, old: Tuple[str, Table], new_name: str, new_headings: Mapping[str, str]) -> str:
    """The reference after its dataset, or columns of it ({old heading: new heading}), got other names."""
    old_name, table = old
    try:
        reference = _read_names(text, {old_name: table})
    except ValueError:
        return text
    headings = [new_headings.get(heading, heading) for heading in reference.table.headings]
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
