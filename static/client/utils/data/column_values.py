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
    complete_rows,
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
    rows = complete_rows(list(read.values()))
    left_out = len(next(iter(read.values())).rows) - len(rows)
    if counted:
        read, values = _counted(read, counted[0], rows)
    else:
        values = {
            key: texts_of(reference, rows) if key == LABELS else numbers_of(reference, rows)
            for key, reference in read.items()
        }
    dataset = next(iter(read.values())).dataset
    source = DataSource(dataset, {key: reference.text for key, reference in read.items()}, _digest(values))
    return ColumnValues(values, source, left_out)


def _counted(
    read: Dict[str, Reference], key: str, rows: Sequence[int]
) -> Tuple[Dict[str, Reference], Dict[str, List[Any]]]:
    """How often each value comes, with the values as the labels."""
    reference = read[key]
    others = [other for other in read.values() if other is not reference]
    if key != "values" or any(other.heading != reference.heading for other in others):
        raise ValueError(f"'{reference.text}' counts the values of one column, which are the labels then")
    counts = counts_of(reference, rows)
    return {key: reference}, {key: list(counts.values()), LABELS: list(counts)}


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

    def after_renaming(self, old: Tuple[str, Table], new: Tuple[str, Table]) -> "DataSource":
        """The source with the new names of the dataset and its columns."""
        renamed = {key: renamed_reference(text, old, new) for key, text in self.references.items()}
        return DataSource(new[0], renamed, self._digest)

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
    """A short text that differs for other values or another order."""
    parts = []
    for key in sorted(values):
        numbers = [value if isinstance(value, (int, float)) else _text_number(value) for value in values[key]]
        try:
            sums = (math.fsum(numbers), math.fsum([(index + 1) * number for index, number in enumerate(numbers)]))
        except OverflowError:
            sums = (max(numbers), min(numbers))
        parts.append(f"{len(numbers)}:{sums[0]:.12g}:{sums[1]:.12g}")
    return "/".join(parts)


def _text_number(text: str) -> int:
    return sum([(index + 1) * ord(character) for index, character in enumerate(text)])
