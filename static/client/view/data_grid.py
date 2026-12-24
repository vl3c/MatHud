"""The table of the Data tab: an editable grid that builds only the rows in sight.

The headings and the row numbers stay in place while the rest scrolls. A fixed number of row
elements is reused for whichever rows are in sight, so a table of 5000 rows costs no more than
one of 50; the column widths and alignments are CSS variables on the sheet, so changing them
touches no cell.

Editing works as in a spreadsheet: click a cell or a heading and type; Enter goes down, Tab to
the right (both with Shift the other way), the up and down arrows move, Esc cancels, and leaving
the field keeps what was typed. The row after the last one is empty and becomes a row when
something is typed into it. The grid itself changes nothing: it hands each edit to ``GridEdits``.

Cells are set as text, never as HTML.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, Tuple

from browser import html, window

from utils.data.table import Column, Table
from utils.data.table_text import read_block

ROW_HEIGHT = 27
HEAD_HEIGHT = 29
NUMBER_WIDTH = 52
_ADD_WIDTH = 34
_ROWS_BEYOND = 4
_NARROWEST, _WIDEST = 64, 260
_CHARACTER_WIDTH = 8
_CELL_PADDING = 28
_CELLS_MEASURED = 200
_HEADING_ROW = -1

Place = Tuple[int, int]


class GridEdits(Protocol):
    """What the grid asks for; each answers whether it was done."""

    def can_edit(self) -> bool: ...

    def set_cell(self, row: int, column: int, text: str) -> bool: ...

    def paste_text(self, row: int, column: int, text: str) -> bool: ...

    def rename_column(self, column: int, heading: str) -> bool: ...

    def add_column(self) -> bool: ...

    def delete_row(self, row: int) -> bool: ...

    def delete_column(self, column: int) -> bool: ...


class _Row:
    """One row element and what it shows now."""

    __slots__ = ("element", "number", "cells", "row")

    def __init__(self, element: Any, number: Any, cells: List[Any]) -> None:
        self.element = element
        self.number = number
        self.cells = cells
        self.row = -1


class DataGrid:
    """Shows a table inside a scrolling element and turns typing into edits.

    A press on a cell or button does not take the focus from the open field (``keep_focus``), so what was typed is
    kept by the click and not before it: the table never moves away between the press and the click.
    """

    def __init__(self, element: Any, edits: GridEdits) -> None:
        self.element = element
        self._edits = edits
        self._table: Optional[Table] = None
        self._sheet: Any = None
        self._headings: List[Any] = []
        self._rows: List[_Row] = []
        self._widths: List[int] = []
        self._measured: Dict[int, Tuple[Column, int]] = {}
        self._editor: Any = None
        self._editing: Optional[Place] = None
        self._last_place: Place = (0, 0)

    def attach(self) -> "DataGrid":
        """Follow scrolling, resizing, clicks and keys."""
        self.element.attrs["tabindex"] = "0"
        self.element.attrs["role"] = "grid"
        self.element.attrs["aria-label"] = "Table"
        self.element.bind("mousedown", keep_focus)
        self.element.bind("scroll", lambda _event: self._fill_rows())
        self.element.bind("click", self._on_click)
        self.element.bind("keydown", self._on_key)
        if hasattr(window, "ResizeObserver"):
            window.ResizeObserver.new(lambda *_args: self._fill_rows()).observe(self.element)
        return self

    # ------------------------------------------------------------------
    # Showing
    # ------------------------------------------------------------------
    def show(self, table: Optional[Table]) -> None:
        """Show a table in place of the one before; an open field is closed without keeping it."""
        self.close_editor()
        before, self._table = self._table, table
        if table is None:
            self._sheet = None
            self.element.clear()
            return
        if self._sheet is None or before is None or len(before.columns) != len(table.columns):
            self._build_sheet(len(table.columns))
        self._lay_out(table)
        self._fill_rows(again=True)

    def scroll_to_start(self) -> None:
        self.element.scrollTop = 0
        self.element.scrollLeft = 0
        self._last_place = (0, 0)

    def _build_sheet(self, columns: int) -> None:
        self.element.clear()
        self._rows = []
        self._headings = []
        self._sheet = html.DIV(Class="data-sheet")
        head = html.DIV(Class="data-row data-head", role="row")
        head <= html.DIV(Class="data-number")
        for column in range(columns):
            heading = html.SPAN(Class="data-heading-text")
            cell = html.DIV(Class="data-cell data-heading", role="columnheader", title="Click to rename")
            cell.attrs["data-column"] = str(column)
            cell.attrs["style"] = _column_style(column)
            cell <= heading
            cell <= _delete_button("Delete this column")
            head <= cell
            self._headings.append(heading)
        head <= html.BUTTON("+", type="button", Class="data-add-column", title="Add a column")
        self._sheet <= head
        self.element <= self._sheet

    def _lay_out(self, table: Table) -> None:
        self._widths = [self._width_of(index, column) for index, column in enumerate(table.columns)]
        for index, column in enumerate(table.columns):
            is_number = column.numbers(table.decimal) is not None
            self._sheet.style.setProperty(f"--width-{index}", f"{self._widths[index]}px")
            self._sheet.style.setProperty(f"--align-{index}", "right" if is_number else "left")
            if self._headings[index].text != column.heading:
                self._headings[index].text = column.heading
        self._sheet.style.width = f"{NUMBER_WIDTH + sum(self._widths) + _ADD_WIDTH}px"
        self.element.attrs["aria-rowcount"] = str(table.row_count + 1)
        self._sheet.style.height = f"{HEAD_HEIGHT + (table.row_count + 1) * ROW_HEIGHT}px"

    def _width_of(self, index: int, column: Column) -> int:
        """Wide enough for the longest of the first cells, within limits; kept while the column stays the same."""
        known = self._measured.get(index)
        if known is not None and known[0] is column:
            return known[1]
        longest = max(len(text) for text in (column.heading, *column.cells[:_CELLS_MEASURED]))
        width = min(_WIDEST, max(_NARROWEST, longest * _CHARACTER_WIDTH + _CELL_PADDING))
        self._measured[index] = (column, width)
        return width

    def _fill_rows(self, again: bool = False) -> None:
        """Put the rows in sight into the row elements; ``again`` also those that are there already."""
        table = self._table
        if table is None or self._sheet is None:
            return
        in_sight = int(self.element.clientHeight / ROW_HEIGHT) + 2
        first = max(0, int(self.element.scrollTop / ROW_HEIGHT) - _ROWS_BEYOND)
        last = min(table.row_count, first + in_sight + 2 * _ROWS_BEYOND)
        while len(self._rows) < last - first + 1:
            self._rows.append(self._new_row(len(table.columns)))
            again = True  # another count puts the rows into other elements
        for row in range(first, first + len(self._rows)):
            shown = self._rows[row % len(self._rows)]
            if again or shown.row != row:
                self._fill_row(shown, row, table)

    def _new_row(self, columns: int) -> _Row:
        element = html.DIV(Class="data-row", role="row")
        number_text = html.SPAN()
        number = html.DIV(Class="data-number", role="rowheader")
        number <= number_text
        number <= _delete_button("Delete this row")
        element <= number
        cells = []
        for column in range(columns):
            cell = html.DIV(Class="data-cell", role="gridcell")
            cell.attrs["data-column"] = str(column)
            cell.attrs["style"] = _column_style(column)
            element <= cell
            cells.append(cell)
        self._sheet <= element
        return _Row(element, number_text, cells)

    @staticmethod
    def _fill_row(shown: _Row, row: int, table: Table) -> None:
        shown.row = row
        if row > table.row_count:
            shown.element.style.display = "none"
            return
        is_new = row == table.row_count
        shown.element.style.display = "flex"
        shown.element.style.top = f"{HEAD_HEIGHT + row * ROW_HEIGHT}px"
        shown.element.attrs["data-row"] = str(row)
        shown.element.className = "data-row data-new-row" if is_new else "data-row"
        shown.element.attrs["aria-rowindex"] = str(row + 2)
        shown.number.text = "+" if is_new else str(row + 1)
        for cell, column in zip(shown.cells, table.columns):
            cell.text = "" if is_new else column.cells[row]

    # ------------------------------------------------------------------
    # Clicks and keys on the grid
    # ------------------------------------------------------------------
    def _on_click(self, event: Any) -> None:
        target = event.target
        if target.classList.contains("data-editor"):
            return
        is_button = str(target.tagName) == "BUTTON"
        if is_button and not self.keep_typed():
            return
        if target.classList.contains("data-add-column"):
            if self._edits.add_column() and self._table is not None:
                self.edit((_HEADING_ROW, len(self._table.columns) - 1))
            return
        row, column = _attribute(target, "data-row"), _attribute(target, "data-column")
        if target.classList.contains("data-delete"):
            if column is not None:
                self._edits.delete_column(column)
            elif row is not None:
                self._edits.delete_row(row)
        elif column is not None:
            self.edit((_HEADING_ROW if row is None else row, column))

    def _on_key(self, event: Any) -> None:
        """Enter on the grid itself opens the cell edited last."""
        if self._editing is None and event.key == "Enter" and self._table is not None:
            event.preventDefault()
            row, column = self._last_place
            self.edit((min(row, self._table.row_count), min(column, len(self._table.columns) - 1)))

    # ------------------------------------------------------------------
    # The field for typing
    # ------------------------------------------------------------------
    @property
    def is_editing(self) -> bool:
        return self._editing is not None

    def edit(self, place: Place) -> None:
        """Open the field over a cell, or over a heading (row -1)."""
        table = self._table
        if table is None or not self.keep_typed() or not self._edits.can_edit():
            return
        table = self._table or table
        row, column = place
        if not (_HEADING_ROW <= row <= table.row_count and 0 <= column < len(table.columns)):
            return
        self._last_place = (max(row, 0), column)
        self._bring_into_sight(row, column)
        editor: Any = html.INPUT(type="text", Class="data-editor", autocomplete="off", spellcheck="false")
        editor.value = self._text_at(place)
        editor.attrs["aria-label"] = (
            f"Name of column {column + 1}" if row == _HEADING_ROW else f"{table.headings[column]}, row {row + 1}"
        )
        editor.style.left = f"{NUMBER_WIDTH + sum(self._widths[:column])}px"
        editor.style.width = f"{self._widths[column]}px"
        if row == _HEADING_ROW:
            editor.classList.add("data-heading-editor")
        else:
            editor.style.top = f"{HEAD_HEIGHT + row * ROW_HEIGHT}px"
        editor.bind("keydown", self._on_editor_key)
        editor.bind("blur", self._on_editor_blur)
        editor.bind("paste", self._on_editor_paste)
        self._editing, self._editor = place, editor
        (self._sheet.children[0] if row == _HEADING_ROW else self._sheet) <= editor
        editor.focus({"preventScroll": True})
        editor.select()

    def close_editor(self) -> None:
        """Close the field without keeping what was typed."""
        editor, self._editor, self._editing = self._editor, None, None
        if editor is not None:
            editor.remove()  # its blur event finds nothing being edited

    def discard_typed(self) -> bool:
        """Close the field; True when something was typed into it, which is lost."""
        had_typed = self._editing is not None and self._typed() != self._text_at(self._editing)
        self.close_editor()
        return had_typed

    def _typed(self) -> str:
        return str(self._editor.value).strip()

    def keep_typed(self) -> bool:
        """Hand what was typed to the edits and close the field; False leaves it open to be corrected."""
        if self._editing is None or self._table is None:
            return True
        (row, column), typed = self._editing, self._typed()
        if typed != self._text_at(self._editing):
            if row == _HEADING_ROW:
                done = self._edits.rename_column(column, typed)
            else:
                done = self._edits.set_cell(row, column, typed)
            if not done:
                return False
        self.close_editor()
        return True

    def _text_at(self, place: Place) -> str:
        row, column = place
        if self._table is None or row >= self._table.row_count:
            return ""
        shown = self._table.columns[column]
        return str(shown.heading if row == _HEADING_ROW else shown.cells[row])

    def _on_editor_key(self, event: Any) -> None:
        if self._editing is None or getattr(event, "isComposing", False):
            return
        event.stopPropagation()
        row, column = self._editing
        if event.key == "Escape":
            self.close_editor()
            self.element.focus({"preventScroll": True})
        elif event.key == "Enter":
            self._keep_and_go(event, (row - 1 if event.shiftKey else row + 1, column))
        elif event.key == "ArrowDown":
            self._keep_and_go(event, (row + 1, column))
        elif event.key == "ArrowUp":
            self._keep_and_go(event, (row - 1, column))
        elif event.key == "Tab":
            self._keep_and_go(event, self._beside((row, column), -1 if event.shiftKey else 1))

    def _keep_and_go(self, event: Any, place: Place) -> None:
        event.preventDefault()
        if self.keep_typed():
            self.edit(place)
            if self._editing is None:
                self.element.focus({"preventScroll": True})

    def _beside(self, place: Place, step: int) -> Place:
        """The next or the previous cell, on another row past the ends of one."""
        row, column = place
        width = len(self._table.columns) if self._table is not None else 1
        if 0 <= column + step < width:
            return row, column + step
        return row + step, 0 if step > 0 else width - 1

    def _on_editor_blur(self, _event: Any) -> None:
        if not self.keep_typed():
            self.close_editor()

    def _on_editor_paste(self, event: Any) -> None:
        """Several cells copied from a spreadsheet go into the cells from this one on."""
        if self._editing is None or self._editing[0] == _HEADING_ROW:
            return
        text = str(event.clipboardData.getData("text/plain"))
        block = read_block(text)
        if len(block) == 1 and len(block[0]) == 1:
            return
        event.preventDefault()
        row, column = self._editing
        if self._edits.paste_text(row, column, text):
            self.close_editor()
            self.element.focus({"preventScroll": True})

    def _bring_into_sight(self, row: int, column: int) -> None:
        left = sum(self._widths[:column])
        over = left + self._widths[column] + NUMBER_WIDTH - self.element.clientWidth
        if self.element.scrollLeft > left:
            self.element.scrollLeft = left
        elif self.element.scrollLeft < over:
            self.element.scrollLeft = over
        if row == _HEADING_ROW:
            return
        top = row * ROW_HEIGHT
        below = top + ROW_HEIGHT + HEAD_HEIGHT - self.element.clientHeight
        if self.element.scrollTop > top:
            self.element.scrollTop = top
        elif self.element.scrollTop < below:
            self.element.scrollTop = below
        self._fill_rows()


def keep_focus(event: Any) -> None:
    """Leave the focus in an open field when something beside it is pressed; its click decides what happens."""
    target = event.target
    is_pressable = str(target.tagName) in ("BUTTON", "LABEL") or _is_part_of_row(target)
    if is_pressable and str(target.tagName) != "INPUT":
        event.preventDefault()


def _is_part_of_row(element: Any) -> bool:
    return any(element.classList.contains(name) for name in ("data-cell", "data-number", "data-heading-text"))


def _column_style(column: int) -> str:
    return f"width: var(--width-{column}); text-align: var(--align-{column})"


def _delete_button(title: str) -> Any:
    button = html.BUTTON("×", type="button", Class="data-delete", title=title, tabindex="-1")
    button.attrs["aria-label"] = title
    return button


def _attribute(element: Any, name: str) -> Optional[int]:
    """The number an attribute holds, on the element or the nearest one around it inside the grid."""
    while element is not None and not element.classList.contains("data-sheet"):
        value = element.attrs.get(name)
        if value is not None:
            return int(value)
        element = element.parentElement
    return None
