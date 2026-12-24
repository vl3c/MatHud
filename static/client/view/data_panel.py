"""The Data tab: the datasets by name, and the chosen one as a table to look at and correct.

The panel shows what the ``DatasetManager`` holds. It follows the canvas (every change of a
dataset draws it), so edits by the AI, undo and a loaded workspace show at once, and each edit
made here is one undo step like any other. While the AI answers nothing can be changed here,
since the change would become part of that answer's undo step.

It is an accelerator: everything it does, the AI does with the dataset tools.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, List, Optional

from browser import document, html

from drawables.dataset import Dataset, check_dataset_name, free_dataset_name
from managers.dataset_manager import columns_that_became_text, reading_note
from utils.data.cell_numbers import COMMA, POINT
from utils.data.table import Table, table_of, unique_headings
from utils.data.table_text import (
    are_default_headings,
    read_block,
    read_table,
    with_first_row_as_headings,
    with_headings_as_first_row,
)
from view.data_grid import DataGrid, Place, keep_focus

if TYPE_CHECKING:
    from managers.dataset_manager import DatasetManager
    from view.canvas import Canvas

PANEL_ID = "data-panel"
LOCKED = "The AI is answering. The tables can be changed when it is done."
_EMPTY_LINES = (
    "No data yet.",
    "Attach a CSV or text file with the paperclip, or copy cells from a spreadsheet and paste them here.",
    "The AI then uses the table by its name: “plot weight against height from heights”.",
)
_USE_FIRST_ROW = "First row to names"
_NAMES_TO_FIRST_ROW = "Names to first row"


class DataPanel:
    """Keeps the Data tab in step with the datasets, and applies the edits made in it."""

    def __init__(
        self,
        manager: "DatasetManager",
        canvas: "Canvas",
        is_locked: Callable[[], bool],
        element: Optional[Any] = None,
        on_count: Optional[Callable[[int], None]] = None,
        comma_locale: bool = False,
    ) -> None:
        """``comma_locale``: the person's language writes 1,5 for one and a half, so new tables do too."""
        self.manager = manager
        self.canvas = canvas
        self.element: Any = element if element is not None else document[PANEL_ID]
        self._is_locked = is_locked
        self._comma_locale = comma_locale
        self._on_count = on_count or (lambda _count: None)
        self._datasets: List[Dataset] = []
        self.dataset: Optional[Dataset] = None
        self._last_name = ""
        self._build()
        self.grid = DataGrid(self._grid_element, self)

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------
    def _build(self) -> None:
        self._names = html.DIV(Class="data-names", role="group")
        self._names.attrs["aria-label"] = "Datasets"
        self._name_field = html.INPUT(type="text", Class="data-name-field", autocomplete="off", spellcheck="false")
        self._name_field.attrs["aria-label"] = "New name of the dataset"
        self._name_field.style.display = "none"
        self._name_field.bind("keydown", self._on_name_key)
        self._name_field.bind("blur", lambda _event: self._keep_name(is_leaving=True))
        self._undo = self._button("Undo", "Undo the last change", self.undo, keeps_typed=False)
        self._first_row = self._button(_USE_FIRST_ROW, "", self.swap_first_row)
        self._comma = html.INPUT(type="checkbox")
        self._comma.bind("change", lambda _event: self.set_decimal_comma(bool(self._comma.checked)))
        comma = html.LABEL(Class="data-comma", title="Numbers are written 1,5 for one and a half")
        comma <= self._comma
        comma <= html.SPAN("Decimal comma")
        self._enlarge = self._button(
            "Enlarge", "Show the table over the whole app (Esc to leave)", self.toggle_large, "data-enlarge"
        )
        self._place: Optional[Place] = None
        self._delete_row = self._button("Delete row", "Delete the row of the open cell", self.delete_row, "", False)
        self._delete_column = self._button(
            "Delete column", "Delete the column of the open cell or name", self.delete_column, "", False
        )
        self._tools = html.DIV(Class="data-tools")
        self._table_tools = [
            self._button("Rename", "Rename this dataset", self.start_renaming),
            self._button("Delete table", "Delete this dataset", self.delete),
            self._first_row,
            comma,
            self._delete_row,
            self._delete_column,
        ]
        for tool in (*self._table_tools, self._undo, self._enlarge):
            self._tools <= tool
        self.show_place(None)
        self._note = html.DIV(Class="data-note", role="status")
        self._empty = html.DIV(Class="data-empty")
        for line in _EMPTY_LINES:
            self._empty <= html.P(line)
        self._grid_element = html.DIV(Class="data-grid")
        self.element.clear()
        for part in (self._names, self._name_field, self._tools, self._empty, self._grid_element, self._note):
            self.element <= part

    def _button(
        self, text: str, title: str, on_click: Callable[[], None], extra_class: str = "", keeps_typed: bool = True
    ) -> Any:
        """A button that first keeps what is being typed."""

        def click(_event: Any) -> None:
            if not keeps_typed or self._keep_typed():
                on_click()

        button = html.BUTTON(text, type="button", Class=f"data-button {extra_class}".strip(), title=title)
        button.bind("click", click)
        return button

    def attach(self) -> "DataPanel":
        """Follow the canvas, and show what is there."""
        self.grid.attach()
        self.canvas.add_draw_listener(self.refresh)
        self.element.bind("mousedown", keep_focus)
        document.bind("keydown", self._on_key)
        self._show_datasets()
        return self

    # ------------------------------------------------------------------
    # Showing
    # ------------------------------------------------------------------
    def refresh(self) -> None:
        """Show the datasets as they are now (after every draw; cheap when none changed)."""
        datasets = self.manager.datasets
        if len(datasets) == len(self._datasets) and all(a is b for a, b in zip(datasets, self._datasets)):
            return
        self.note("")
        self._show_datasets()

    def _show_datasets(self) -> None:
        before, self._datasets = self._datasets, self.manager.datasets
        chosen = self._chosen_now(before)
        self._on_count(len(self._datasets))
        self._show(chosen)

    def _chosen_now(self, before: List[Dataset]) -> Optional[Dataset]:
        """A dataset that has just come, else the one shown before, else the one now in its place."""
        now = self._datasets
        if not now:
            return None
        if self.dataset is None:  # after a workspace was loaded or a deletion undone, the one shown before
            return next((dataset for dataset in now if dataset.name == self._last_name), now[-1])
        known = [dataset.name for dataset in before]
        new = [dataset for dataset in now if dataset.name not in known]
        if len(now) > len(before) and new:
            return new[-1]
        same = [dataset for dataset in now if dataset.name == self.dataset.name]
        same += [dataset for dataset in now if dataset.table is self.dataset.table]  # under another name now
        if same:
            return same[0]
        index = known.index(self.dataset.name) if self.dataset.name in known else 0
        return now[min(index, len(now) - 1)]

    def choose(self, name: str) -> None:
        """Show another dataset."""
        for dataset in self._datasets:
            if dataset.name == name and dataset is not self.dataset:
                self.note("")
                self._show(dataset)

    def _chooser(self, name: str) -> Callable[[], None]:
        return lambda: self.choose(name)

    def _show(self, dataset: Optional[Dataset]) -> None:
        is_other = dataset is None or self.dataset is None or dataset.name != self.dataset.name
        self.dataset = dataset
        if dataset is not None:
            self._last_name = dataset.name
        self._name_field.style.display = "none"
        self._show_names()
        self._show_tools()
        self._empty.style.display = "none" if dataset is not None else "block"
        self._grid_element.style.display = "block" if dataset is not None else "none"
        if is_other:
            self.grid.scroll_to_start()
        self.grid.show(dataset.table if dataset is not None else None)
        if dataset is not None:
            self._comma.checked = dataset.table.decimal == COMMA
            self._show_first_row_button(dataset.table)

    def _show_tools(self) -> None:
        """Without a dataset only Undo stays, to bring a deleted one back, and the way out of the large view."""
        has_table = self.dataset is not None
        for tool in self._table_tools:
            tool.style.display = "" if has_table else "none"
        self._undo.style.display = "" if self._last_name else "none"
        self._enlarge.style.display = "" if has_table or self.is_large else "none"

    def _show_names(self) -> None:
        """A button for each dataset; built again only when the names or the choice changed."""
        chosen = self.dataset.name if self.dataset is not None else ""
        wanted = "\n".join([chosen, *(dataset.name for dataset in self._datasets)])
        if self._names.attrs.get("data-shown") == wanted:
            return
        self._names.attrs["data-shown"] = wanted
        self._names.clear()
        for dataset in self._datasets:
            button = self._button(dataset.name, "", self._chooser(dataset.name), "data-name")
            button.attrs["aria-pressed"] = "true" if dataset.name == chosen else "false"
            self._names <= button
        self._names <= self._button("+ New table", "An empty table to type or paste into", self.add_empty, "data-new")

    def _show_first_row_button(self, table: Table) -> None:
        text = _USE_FIRST_ROW if table.row_count and are_default_headings(table.headings) else _NAMES_TO_FIRST_ROW
        self._first_row.text = text
        self._first_row.title = (
            "The names of the columns are data: put them into the first row"
            if text == _NAMES_TO_FIRST_ROW
            else "The first row holds the names of the columns"
        )

    def note(self, text: str) -> None:
        """A line above the table: what was done, or why something was not."""
        self._note.text = text
        self._note.style.display = "block" if text else "none"

    def _note_first(self, text: str) -> None:
        """A sentence before those that an edit left, such as the plots that are out of date now."""
        self.note(f"{text} {self._note.text}".strip())

    # ------------------------------------------------------------------
    # Edits of the table
    # ------------------------------------------------------------------
    def set_cell(self, row: int, column: int, text: str) -> bool:
        def edit(table: Table) -> Table:
            if row < table.row_count:
                return table.with_cells({(row, column): text})
            return table.with_rows_added([[text if index == column else "" for index in range(len(table.columns))]])

        return self._change(edit)

    def paste_text(self, row: int, column: int, text: str) -> bool:
        """Write the pasted cells over the table from a place on; a table nobody touched yet becomes the pasted one."""

        if row < 0:
            return self._paste_names(column, read_block(text))
        table = self.dataset.table if self.dataset is not None else None
        if table is None or table.row_count or column or not are_default_headings(table.headings):
            return self._change(lambda table: table.with_block(row, column, read_block(text)))
        try:
            read = read_table(text, self._comma_locale)
        except ValueError as exc:
            self.note(sentence(exc))
            return False
        if "\t" not in text and all(column.numbers(read.table.decimal) is None for column in read.table.columns):
            return self._change(lambda table: table.with_block(row, column, read_block(text)))  # Smith, John
        is_done = self._change(lambda _table: read.table)
        if is_done:
            self.note(f"As it was read: {reading_note(read)}.")
        return is_done

    def _paste_names(self, column: int, block: List[List[str]]) -> bool:
        """The first line of the pasted cells names the columns from one on, and the others go below."""

        def edit(table: Table) -> Table:
            below = table.with_block(0, column, block[1:]) if len(block) > 1 else table
            if column + len(block[0]) > len(below.columns):
                raise ValueError("there are more names in the pasted line than columns from here on")
            return below.with_headings({column + index: name for index, name in enumerate(block[0])})

        return self._change(edit)

    def rename_column(self, column: int, heading: str) -> bool:
        return self._change(lambda table: table.with_headings({column: heading}))

    def add_column(self) -> bool:
        def edit(table: Table) -> Table:
            return table.with_column(unique_headings([*table.headings, ""])[-1], [""] * table.row_count)

        return self._change(edit)

    def show_place(self, place: Optional[Place]) -> None:
        """Offer to delete the row and the column of the open field."""
        self._place = place
        table = self.dataset.table if self.dataset is not None else None
        self._delete_row.disabled = place is None or table is None or not 0 <= place[0] < table.row_count
        self._delete_column.disabled = place is None

    def delete_row(self) -> None:
        if self._place is not None:
            row = self._place[0]
            if self._change(lambda table: table.without_rows([row])):
                self._note_first(f"Deleted row {row + 1}. Undo brings it back.")

    def delete_column(self) -> None:
        if self._place is not None and self.dataset is not None:
            column = self._place[1]
            heading = self.dataset.table.headings[column]
            if self._change(lambda table: table.without_columns([column])):
                self._note_first(f"Deleted column {heading}. Undo brings it back.")

    def swap_first_row(self) -> None:
        """The first row becomes the names of the columns, or the names the first row."""
        use_first_row = self._first_row.text == _USE_FIRST_ROW
        self._change(with_first_row_as_headings if use_first_row else with_headings_as_first_row)

    def set_decimal_comma(self, comma: bool) -> None:
        is_done = self._keep_typed() and self._change(lambda table: table.with_decimal(COMMA if comma else POINT))
        if not is_done and self.dataset is not None:
            self._comma.checked = self.dataset.table.decimal == COMMA

    def _change(self, edit: Callable[[Table], Table]) -> bool:
        """Apply an edit to the table shown, as one undo step; False with a note when it cannot be."""
        dataset = self.dataset
        if dataset is None or self._refuses():
            return False
        try:
            edited = edit(dataset.table)
            if edited.to_text() == dataset.table.to_text() and edited.decimal == dataset.table.decimal:
                return True
            stay = len(edited.columns) >= len(dataset.table.columns)  # then a new name stands in the old one's place
            new_headings = dict(zip(dataset.table.headings, edited.headings)) if stay else {}
            self.manager.replace(dataset, edited, new_headings=new_headings)
        except ValueError as exc:
            self.note(sentence(exc))
            return False
        self.refresh()
        notes = [sentence(text) for text in columns_that_became_text(dataset.table, edited)]
        self.note(" ".join([*notes, *self._out_of_date_note()]))
        return True

    def _out_of_date_note(self) -> List[str]:
        """Which plots and fits still show the table as it was before a change."""
        names = self.manager.out_of_date(self.dataset) if self.dataset is not None else []
        if not names:
            return []
        verb = "shows" if len(names) == 1 else "show"
        return [f"{' and '.join(names)} still {verb} the data as they were; ask in the chat to draw them again."]

    def can_edit(self) -> bool:
        self._keep_name(is_leaving=True)
        return not self._refuses()

    def _refuses(self) -> bool:
        if self._is_locked():
            self.note(LOCKED)
            return True
        if self._note.text == LOCKED:
            self.note("")
        return False

    # ------------------------------------------------------------------
    # Datasets as a whole
    # ------------------------------------------------------------------
    def add_empty(self) -> None:
        if self._refuses():
            return
        name = free_dataset_name("data", [dataset.name for dataset in self.manager.datasets])
        self.manager.add(name, table_of(["x", "y"], [], COMMA if self._comma_locale else POINT))
        self.refresh()
        self.note("Click a cell to type, or paste cells from a spreadsheet. Click a heading to rename it.")
        self.grid.edit((0, 0))

    def delete(self) -> None:
        dataset = self.dataset
        if dataset is None or self._refuses():
            return
        self.manager.delete_dataset(dataset.name)
        self.refresh()
        self.note(f"Deleted {dataset.name}. Undo brings it back.")

    def undo(self) -> None:
        if self.grid.discard_typed() or self._refuses():
            return
        before = self._datasets
        done = self.canvas.undo()
        self.refresh()
        if not done:
            self.note("There is nothing to undo.")
        elif before is self._datasets:
            self.note("The last change was not in the tables but on the canvas; it is undone.")
        else:
            self._show_undone(before)

    def _show_undone(self, before: List[Dataset]) -> None:
        """Bring the dataset into sight whose change was undone."""
        changed = [dataset for dataset in self._datasets if not any(dataset is other for other in before)]
        if changed and not any(dataset is self.dataset for dataset in changed):
            self.choose(changed[0].name)
            self.note(f"Undone in {changed[0].name}.")

    def start_renaming(self) -> None:
        if self.dataset is None or self._refuses():
            return
        self._name_field.value = self.dataset.name
        self._name_field.style.display = "block"
        self._name_field.focus()
        self._name_field.select()

    def _on_name_key(self, event: Any) -> None:
        event.stopPropagation()
        if event.key == "Escape":
            self._name_field.style.display = "none"
        elif event.key == "Enter" and not getattr(event, "isComposing", False):
            event.preventDefault()
            self._keep_name()

    def _keep_typed(self) -> bool:
        """Keep what stands in an open field before a button does its work; False when it cannot be kept."""
        return self.grid.keep_typed() and self._keep_name()

    def _keep_name(self, is_leaving: bool = False) -> bool:
        """Give the dataset the name typed; one that cannot be used stays in the field until it is left."""
        if self._name_field.style.display == "none" or self.dataset is None:
            return True
        name = str(self._name_field.value).strip()
        if name != self.dataset.name:
            if self._refuses():
                return False
            others = [dataset.name for dataset in self.manager.datasets if dataset is not self.dataset]
            try:
                renamed = self.manager.replace(self.dataset, self.dataset.table, check_dataset_name(name, others))
            except ValueError as exc:
                self.note(sentence(exc))
                if is_leaving:
                    self._name_field.style.display = "none"
                return False
            self.refresh()
            self.choose(renamed.name)
        self.note("")
        self._name_field.style.display = "none"
        return True

    # ------------------------------------------------------------------
    # The table over the whole app
    # ------------------------------------------------------------------
    @property
    def is_large(self) -> bool:
        return bool(self.element.classList.contains("large"))

    def toggle_large(self) -> None:
        self.element.classList.toggle("large")
        self._enlarge.text = "Back" if self.is_large else "Enlarge"
        self._show_tools()

    def _on_key(self, event: Any) -> None:
        if event.key == "Escape" and self.is_large:
            event.preventDefault()  # an explanation on the canvas would take it as well
            self.toggle_large()


def sentence(message: Any) -> str:
    """A message of the managers as a sentence."""
    text = str(message)
    text = text[:1].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else f"{text}."
