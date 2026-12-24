"""The values that plots and fits take from datasets, and what they remember of them.

``read_columns`` turns the references of one tool call (column_reference.py) into lists: values
that belong together (x and y, a bar and its label) keep their rows, and a row that misses one
of them is left out. A ``DataSource`` is kept by what was drawn from them, to tell later whether
the dataset has changed since.

Pure Python: no browser imports.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from utils.data.column_reference import (
    Reference,
    complete,
    counts_of,
    numbers_of,
    read_reference,
    renamed_reference,
    texts_of,
)
from utils.data.table import Table

LABELS = "labels_below"  # the argument that takes the cells as texts


class ColumnValues(NamedTuple):
    values: Dict[str, List[Any]]  # by argument
    source: "DataSource"
    rows_left_out: int


def read_columns(references: Mapping[str, str], tables: Mapping[str, Table]) -> ColumnValues:
    """The lists that some arguments of one call name.

    Raises:
        ValueError: A reference cannot be read, holds texts where numbers are needed, or the
            arguments name different rows
    """
    read = {key: read_reference(text, tables) for key, text in references.items()}
    counted = [key for key, reference in read.items() if reference.is_count]
    before = next(iter(read.values()))
    read = dict(zip(read, complete(list(read.values()))))
    left_out = len(before.rows) - len(next(iter(read.values())).rows)
    if counted:
        read, values = _counted(read, counted[0])
    else:
        values = {
            key: texts_of(reference) if key == LABELS else numbers_of(reference) for key, reference in read.items()
        }
    dataset = before.dataset
    source = DataSource(dataset, {key: reference.text for key, reference in read.items()}, _digest(values))
    return ColumnValues(values, source, left_out)


def _counted(read: Dict[str, Reference], key: str) -> Tuple[Dict[str, Reference], Dict[str, List[Any]]]:
    """How often each value comes, with the values as the labels."""
    reference = read[key]
    others = [other for other in read.values() if other is not reference]
    if key != "values":
        raise ValueError("count(...) is for plot_bars, compute_descriptive_statistics and chi_squared_test only")
    if any(other.heading != reference.heading for other in others):
        raise ValueError(f"'{reference.text}' counts the values of one column, which are the labels then")
    counts = counts_of(reference)
    return {key: reference}, {key: [count for _, count in counts], LABELS: [label for label, _ in counts]}


class DataSource:
    """What a plot or a fit was made from; it never changes.

    Attributes:
        dataset: The dataset's name.
        references: The column for each argument, such as {"data": "heights.weight where sex = F"}.
    """

    def __init__(self, dataset: str, references: Mapping[str, str], digest: str) -> None:
        self.dataset = dataset
        self.references: Dict[str, str] = dict(references)
        self._digest = digest

    def is_out_of_date(self, tables: Mapping[str, Table]) -> bool:
        """Whether the dataset gives other values now; False when there is no such dataset any more."""
        table = tables.get(self.dataset)
        if table is None:
            return False
        key = f"{self._digest} {self.references}"
        if key not in table.comparisons:
            table.comparisons[key] = self._differs(table)
        known: bool = table.comparisons[key]
        return known

    def _differs(self, table: Table) -> bool:
        try:
            values = read_columns(self.references, {self.dataset: table}).values
        except ValueError:
            return True
        return _digest(values) != self._digest

    def after_renaming(self, table: Table, new_name: str, new_headings: Mapping[str, str]) -> "DataSource":
        """The source with the new names of the dataset and of columns of its table before the change."""
        old = (self.dataset, table)
        renamed = {key: renamed_reference(text, old, new_name, new_headings) for key, text in self.references.items()}
        return DataSource(new_name, renamed, self._digest)

    # ------------------------------------------------------------------
    # Saved with the drawing
    # ------------------------------------------------------------------
    def to_state(self) -> Dict[str, Any]:
        return {"dataset": self.dataset, "references": dict(self.references), "digest": self._digest}

    @staticmethod
    def from_state(state: Any) -> Optional["DataSource"]:
        """The saved source; None when there is none that can be read."""
        if not isinstance(state, dict) or not isinstance(state.get("references"), dict):
            return None
        references = {str(key): str(text) for key, text in state["references"].items()}
        return DataSource(str(state.get("dataset") or ""), references, str(state.get("digest") or ""))

    def __deepcopy__(self, memo: Dict[int, Any]) -> "DataSource":
        """Itself: a source never changes."""
        return self


def _digest(values: Mapping[str, Sequence[Any]]) -> str:
    """A short text that differs for other values or another order.

    The weights of the last sum are no whole numbers, so that changes such as +1, -2, +1 do not cancel out.
    """
    parts = []
    for key in sorted(values):
        numbers = [value if isinstance(value, (int, float)) else _text_number(value) for value in values[key]]
        try:
            weighted = math.fsum([math.sqrt(index + 2) * number for index, number in enumerate(numbers)])
            sums = (math.fsum(numbers), weighted)
        except OverflowError:
            sums = (max(numbers), min(numbers))
        parts.append(f"{len(numbers)}:{sums[0]:.17g}:{sums[1]:.17g}")
    return "/".join(parts)


def _text_number(text: str) -> int:
    """A number that differs for other texts; small enough that JavaScript keeps all of its digits."""
    number = 7
    for character in text:
        number = (number * 1000003 + ord(character)) % 2147483647
    return number
