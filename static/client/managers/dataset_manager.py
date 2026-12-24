"""Datasets (named tables): create, read, edit and delete them, and compute columns.

A dataset (drawables/dataset.py) is a table with a name. The tools name columns by their
headings and count rows from 1; an edit applies all of a call or nothing of it, as one undo
step, and answers with what the table holds now, so that the model need not read it again.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

from drawables.dataset import Dataset, check_dataset_name
from managers.drawn_from_data import follow_names, out_of_date
from managers.redraw import redraw_if_enabled
from utils.data.cell_numbers import COMMA, given_number_text, read_number
from utils.data.column_expression import compute_column
from utils.data.name_match import column_index, listed, match_name, unquoted
from utils.data.row_filter import rows_where, why_no_numbers
from utils.data.table import Table, clean_cell
from utils.data.table_text import ReadTable, read_table

if TYPE_CHECKING:
    from managers.drawables_container import DrawablesContainer
    from view.canvas import Canvas

MAX_TOTAL_CHARACTERS = 2_000_000
MAX_ROWS_READ = 200
MAX_CELLS_READ = 2000
_CHANGED_ROWS_SHOWN = 10
_POINT_DECIMAL = re.compile(r"^-?\d+\.\d+$")


class DatasetManager:
    """Owns the canvas's datasets."""

    def __init__(self, canvas: "Canvas", drawables: "DrawablesContainer") -> None:
        self.canvas = canvas
        self.drawables = drawables
        self._last_revision = 0  # of any dataset, so that an edit after an undo has a number of its own

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------
    @property
    def datasets(self) -> List[Dataset]:
        return [dataset for dataset in self.drawables.Datasets if isinstance(dataset, Dataset)]

    def get_dataset(self, name: str) -> Optional[Dataset]:
        """The dataset with the name, regardless of case; None when there is none."""
        datasets = self.datasets
        index = match_name(str(name or "").strip(), [dataset.name for dataset in datasets])
        return None if index is None else datasets[index]

    def has_dataset(self, name: str) -> bool:
        """Whether a dataset has exactly the name, regardless of case."""
        return str(name or "").strip().casefold() in [dataset.name.casefold() for dataset in self.datasets]

    def require_dataset(self, name: str) -> Dataset:
        """
        Raises:
            ValueError: No dataset has the name
        """
        dataset = self.get_dataset(name)
        if dataset is None:
            names = [dataset.name for dataset in self.datasets]
            there = f"the datasets are {listed(names)}" if names else "there are none yet"
            raise ValueError(f"there is no dataset '{name}'; {there}")
        return dataset

    # ------------------------------------------------------------------
    # Changes, for the tools, the Data tab and restoring a workspace
    # ------------------------------------------------------------------
    def add(self, name: str, table: Table, revision: int = 0) -> Dataset:
        """A new dataset (one undo step).

        Raises:
            ValueError: The name cannot be used, or the datasets together would grow too large
        """
        checked = check_dataset_name(name, [dataset.name for dataset in self.datasets])
        self._check_total_size(table)
        dataset = Dataset(checked, table, revision)
        self.canvas.archive()
        self.drawables.add(dataset)
        redraw_if_enabled(self.canvas)
        return dataset

    def replace(
        self,
        dataset: Dataset,
        table: Table,
        new_name: str = "",
        new_headings: Optional[Mapping[str, str]] = None,
    ) -> Dataset:
        """The dataset with another table, name or both, in the same place (one undo step).

        ``new_headings`` ({old: new}) names the columns that were renamed, for the plots made from them.

        Raises:
            ValueError: The name cannot be used, or the datasets together would grow too large
        """
        if new_name and new_name != dataset.name:
            new_name = check_dataset_name(new_name, [other.name for other in self.datasets if other is not dataset])
        self._check_total_size(table, replaced=dataset)
        edited = dataset.edited(table, new_name, self._last_revision + 1)
        self._last_revision = edited.revision
        self.canvas.archive()
        self.drawables.replace(dataset, edited)
        follow_names(self.drawables, dataset, edited.name, new_headings or {})
        redraw_if_enabled(self.canvas)
        return edited

    def delete_dataset(self, name: str) -> bool:
        """Delete a dataset; plots and fits made from it stay."""
        dataset = self.get_dataset(name)
        if dataset is None:
            return False
        self.canvas.archive()
        self.drawables.remove(dataset)
        redraw_if_enabled(self.canvas)
        return True

    def put_in_place_of(self, dataset: Dataset, other: Dataset) -> Dataset:
        """The table of one dataset under the name of another, which it replaces (one undo step)."""
        merged = other.edited(dataset.table, revision=self._last_revision + 1)
        self._last_revision = merged.revision
        self.canvas.archive()
        self.drawables.remove(dataset)
        self.drawables.replace(other, merged)
        follow_names(self.drawables, dataset, merged.name, {})
        redraw_if_enabled(self.canvas)
        return merged

    def _check_total_size(self, table: Table, replaced: Optional[Dataset] = None) -> None:
        kept = sum(len(dataset.table.to_text()) for dataset in self.datasets if dataset is not replaced)
        if kept + len(table.to_text()) > MAX_TOTAL_CHARACTERS:
            raise ValueError(
                f"the datasets together would hold more than {MAX_TOTAL_CHARACTERS} characters; delete one first"
            )

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------
    def create_dataset(self, name: str, table: str) -> Dict[str, Any]:
        """A dataset from the text of a table.

        Raises:
            ValueError: The name cannot be used, or the text holds no table
        """
        text = str(table or "")
        if "\n" not in text:  # line breaks escaped twice
            text = text.replace("\\n", "\n")
        if self.has_dataset(name):
            raise ValueError(
                f"there is already a dataset '{name}'; choose another name, or change it with update_dataset"
            )
        _check_is_no_json(text)
        read = read_table(text, headings_first=True)
        answer = {**_description(read.table), "read_as": reading_note(read)}
        return {"dataset": self.add(name, read.table).name, **answer}

    def read_dataset(
        self,
        name: str,
        columns: Optional[Sequence[str]] = None,
        where: Optional[str] = None,
        start_row: Optional[int] = None,
        row_count: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Rows of a dataset, each with its number first; numbers as numbers, missing cells as null.

        Raises:
            ValueError: No such dataset, column or category, or a condition that cannot be read
        """
        dataset = self.require_dataset(name)
        table = dataset.table
        named = [name for name in _as_list(columns) if name != "row" or "row" in table.headings]  # row is always there
        indexes = [column_index(name, table.headings) for name in named] or list(range(len(table.columns)))
        fitting = rows_where(table, where) if where and where.strip() else list(range(table.row_count))
        first = _whole(start_row, "start_row") if start_row is not None else 1
        rest = [row for row in fitting if row + 1 >= first]
        most = max(1, min(MAX_ROWS_READ, MAX_CELLS_READ // len(indexes)))
        shown = rest[: min(most, _whole(row_count, "row_count") if row_count is not None else most)]
        result: Dict[str, Any] = {
            "dataset": dataset.name,
            "columns": ["row", *(table.headings[index] for index in indexes)],
            "rows": [[row + 1, *(table.value(row, index) for index in indexes)] for row in shown],
            "rows_in_dataset": table.row_count,
        }
        if where and where.strip():
            result["rows_that_fit"] = len(fitting)
        if fitting and not rest:
            result["note"] = f"no row from {first} on; the last one that fits is {fitting[-1] + 1}"
        if len(shown) < len(rest):
            result["more"] = f"{len(rest) - len(shown)} more rows; go on with start_row {rest[len(shown)] + 1}"
        return result

    def update_dataset(
        self,
        name: str,
        new_name: Optional[str] = None,
        set_cells: Optional[Sequence[Dict[str, Any]]] = None,
        add_rows: Optional[Sequence[Sequence[Any]]] = None,
        delete_rows: Optional[Sequence[int]] = None,
        delete_where: Optional[str] = None,
        rename_columns: Optional[Sequence[Dict[str, Any]]] = None,
        delete_columns: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Edit a dataset; rows and columns mean the table before the call.

        Raises:
            ValueError: Any part of the call cannot be done (then nothing is), or it changes nothing
        """
        dataset = self.require_dataset(name)
        table = dataset.table
        cells = _cell_changes(table, _as_list(set_cells))
        dropped = {self._row(table, row) for row in _as_list(delete_rows)}
        if delete_where and delete_where.strip():
            fitting = rows_where(table, delete_where)
            if not fitting:
                raise ValueError(f"no row fits '{delete_where}', so nothing was changed")
            dropped.update(fitting)
        lost = sorted(row + 1 for row, _ in cells if row in dropped)
        if lost:
            raise ValueError(f"row {lost[0]} is both changed and deleted; nothing was done")
        renamed = _renamed_columns(table, _as_list(rename_columns))
        dropped_columns = {column_index(column, table.headings) for column in _as_list(delete_columns)}
        new_headings = {
            table.headings[index]: clean_cell(heading)
            for index, heading in renamed.items()
            if index not in dropped_columns
        }
        added = _added_rows(table, add_rows or [])

        edited = table.with_cells(cells) if cells else table
        edited = edited.without_rows(dropped) if dropped else edited
        edited = edited.with_rows_added(added) if added else edited
        if dropped_columns:
            edited = edited.without_columns(dropped_columns)
            renamed = {
                index - sum(1 for dropped_column in dropped_columns if dropped_column < index): heading
                for index, heading in renamed.items()
                if index not in dropped_columns
            }
        edited = edited.with_headings(renamed) if renamed else edited
        wanted_name = str(new_name or "").strip()
        if edited.to_text() == table.to_text() and wanted_name in ("", dataset.name):
            raise ValueError(f"nothing was changed: dataset '{dataset.name}' already is like that")
        changed_rows = _rows_after(cells, dropped, table.row_count, len(added))
        answer = _edit_report(table, edited, changed_rows, len(dropped))
        return self._answer_after(self.replace(dataset, edited, wanted_name, new_headings), answer)

    def compute_column(self, dataset: str, column: str, expression: str) -> Dict[str, Any]:
        """A column worked out from others, added at the end or in place of the one with its name.

        Raises:
            ValueError: No such dataset, or an expression that cannot be worked out
        """
        found = self.require_dataset(dataset)
        table = found.table
        heading = clean_cell(column or "")
        if heading not in table.headings:
            heading = unquoted(heading).strip()
        is_new = heading not in table.headings
        computed = compute_column(table, str(expression or ""))
        edited = table.with_column(heading, computed.cells)
        index = len(table.columns) if is_new else table.headings.index(heading)
        answer: Dict[str, Any] = {
            "column": edited.columns[index].figures(edited.decimal),
            "expression": expression,
            "replaced": not is_new,
            "first_values": [edited.value(row, index) for row in range(min(5, table.row_count))],
        }
        if computed.sliders:  # height, where the column is called height (cm)
            answer["sliders_used"] = computed.sliders
        reasons = [(computed.without_value, "a column it uses has no value"), (computed.undefined, "it is undefined")]
        left_empty = [f"{count} where {reason}" for count, reason in reasons if count]
        if left_empty:
            answer["rows_left_empty"] = ", ".join(left_empty)
        return self._answer_after(self.replace(found, edited), answer)

    def _answer_after(self, dataset: Dataset, answer: Dict[str, Any]) -> Dict[str, Any]:
        """The answer to an edit, naming the plots and fits that show the data as it was."""
        names = out_of_date(self.drawables, dataset)
        behind = {"plots_and_fits_out_of_date": names} if names else {}
        return {"dataset": dataset.name, **answer, **behind}

    def out_of_date(self, dataset: Dataset) -> List[str]:
        """The plots and fits made from the dataset before it was changed."""
        names: List[str] = out_of_date(self.drawables, dataset)
        return names

    @staticmethod
    def _row(table: Table, row: Any) -> int:
        number = _whole(row, "a row")
        if number > table.row_count:
            raise ValueError(f"there is no row {number}; the table has {table.row_count} rows")
        return number - 1


# ----------------------------------------------------------------------
# Answers, worked out before anything is changed
# ----------------------------------------------------------------------
def _description(table: Table) -> Dict[str, Any]:
    return {"rows": table.row_count, "columns": [column.figures(table.decimal) for column in table.columns]}


def _edit_report(before: Table, after: Table, changed_rows: Sequence[int], deleted: int) -> Dict[str, Any]:
    result = _description(after)
    if deleted:
        result["rows_deleted"] = deleted
    if changed_rows:
        shown = changed_rows[:_CHANGED_ROWS_SHOWN]
        columns = range(len(after.columns))
        result["changed_rows"] = [[row + 1, *(after.value(row, index) for index in columns)] for row in shown]
    notes = columns_that_became_text(before, after)
    if notes:
        result["note"] = " ".join(notes)
    return result


def reading_note(read: ReadTable) -> str:
    """How a table was read, for the person or the model to notice a wrong guess."""
    names = "the first line gave the column names" if read.has_headings else "there was no line of column names"
    parts = [names]
    if read.unnamed:
        parts.append(f"some lines have {read.unnamed} more cells than it, perhaps from a comma inside a cell")
    if read.title:
        parts.append(f"the line '{read.title}' above them was left out")
    if read.guessed_number is not None:
        parts.append(f"{read.guessed_number} was read as {_guess(read)}")
    elif read.table.decimal != ".":
        parts.append("the comma was read as the decimal mark")
    return "; ".join(parts)


def _guess(read: ReadTable) -> str:
    number = read_number(read.guessed_number or "", read.table.decimal)
    guess: str = "text" if number is None else given_number_text(number)
    return guess


def columns_that_became_text(before: Table, after: Table) -> List[str]:
    """A sentence for each column that held numbers before an edit and no longer does."""
    numeric = {column.heading for column in before.columns if column.numbers(before.decimal) is not None}
    return [
        f"{why_no_numbers(column, after.decimal)}."
        for column in after.columns
        if column.heading in numeric and column.numbers(after.decimal) is None
    ]


# ----------------------------------------------------------------------
# Reading the arguments of the tools
# ----------------------------------------------------------------------
def _check_is_no_json(text: str) -> None:
    """Refuse a table written as JSON, whose brackets would end up in the cells."""
    if text.strip()[:1] not in ("[", "{"):
        return
    try:
        json.loads(text)
    except Exception:  # Brython raises more than ValueError
        return
    raise ValueError("the table is JSON; write it as lines, the column names first, cells apart by commas or tabs")


def _as_list(given: Any) -> List[Any]:
    """The items given; a single one may come without its list."""
    if given is None:
        return []
    return list(given) if isinstance(given, (list, tuple)) else [given]


def _cell_changes(table: Table, changes: Sequence[Dict[str, Any]]) -> Dict[Tuple[int, int], str]:
    cells: Dict[Tuple[int, int], str] = {}
    for change in changes:
        place = (DatasetManager._row(table, change.get("row")), column_index(change.get("column"), table.headings))
        if place in cells:
            raise ValueError(f"row {place[0] + 1} of '{table.headings[place[1]]}' is set twice")
        cells[place] = _cell(change.get("value"), table, place[1])
    return cells


def _added_rows(table: Table, rows: Sequence[Sequence[Any]]) -> List[List[str]]:
    width = len(table.columns)
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != width:
            raise ValueError(f"a new row needs {width} values, one for each of {listed(table.headings)}; null for none")
    return [[_cell(value, table, index) for index, value in enumerate(row)] for row in rows]


def _renamed_columns(table: Table, renames: Sequence[Dict[str, Any]]) -> Dict[int, str]:
    names: Dict[int, str] = {}
    for rename in renames:
        index = column_index(rename.get("column"), table.headings)
        if index in names:
            raise ValueError(f"column '{table.headings[index]}' is renamed twice")
        names[index] = str(rename.get("new_name") or "")
    return names


def _rows_after(cells: Dict[Tuple[int, int], str], dropped: Any, row_count: int, added: int) -> List[int]:
    """Where the changed and the new rows are after the edit."""
    kept = [row for row in range(row_count) if row not in dropped]
    changed = {row for row, _ in cells}
    return [index for index, row in enumerate(kept) if row in changed] + [len(kept) + i for i in range(added)]


def _cell(value: Any, table: Table, column: int) -> str:
    """A value from a tool call as a cell: numbers with the table's decimal mark, null as an empty cell."""
    if value is None:
        return ""
    if isinstance(value, str) and table.decimal == COMMA and _POINT_DECIMAL.match(value.strip()):
        if table.columns[column].numbers(COMMA) is not None:  # not in a column of times such as 9.30
            value = value.strip().replace(".", COMMA)  # the model is shown, and writes, decimal points
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        value = given_number_text(value, table.decimal)
    cell: str = clean_cell(value)
    return cell


def _whole(value: Any, what: str) -> int:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    if number < 1 or not number.is_integer():
        raise ValueError(f"{what} is a whole number from 1, not {value!r}")
    return int(number)
