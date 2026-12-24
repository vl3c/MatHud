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
from managers.dataset_manager import columns_that_became_text
from utils.data.cell_numbers import COMMA, POINT
from utils.data.table import Table, table_of, unique_headings
from utils.data.table_text import default_headings, with_first_row_as_headings, with_headings_as_first_row
from view.data_grid import DataGrid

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
    ) -> None:
        self.manager = manager
        self.canvas = canvas
        self.element: Any = element if element is not None else document[PANEL_ID]
        self._is_locked = is_locked
        self._on_count = on_count or (lambda _count: None)
        self._datasets: List[Dataset] = []
        self.dataset: Optional[Dataset] = None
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
        self._undo = _button("Undo", "Undo the last change", self.undo)
        self._first_row = _button(_USE_FIRST_ROW, "", self.swap_first_row)
        self._comma = html.INPUT(type="checkbox")
        self._comma.bind("change", lambda _event: self.set_decimal_comma(bool(self._comma.checked)))
        comma = html.LABEL(Class="data-comma", title="Numbers are written 1,5 for one and a half")
        comma <= self._comma
        comma <= html.SPAN("Decimal comma")
        self._enlarge = _button(
            "Enlarge", "Show the table over the whole app (Esc to leave)", self.toggle_large, "data-enlarge"
        )
        self._tools = html.DIV(Class="data-tools")
        self._tools <= _button("Rename", "Rename this dataset", self.start_renaming)
        self._tools <= self._first_row
        self._tools <= comma
        self._tools <= _button("Delete", "Delete this dataset", self.delete)
        self._tools <= self._undo
        self._tools <= self._enlarge
        self._note = html.DIV(Class="data-note", role="status")
        self._empty = html.DIV(Class="data-empty")
        for line in _EMPTY_LINES:
            self._empty <= html.P(line)
        self._grid_element = html.DIV(Class="data-grid")
        self.element.clear()
        for part in (self._names, self._name_field, self._tools, self._note, self._empty, self._grid_element):
            self.element <= part

    def attach(self) -> "DataPanel":
        """Follow the canvas, and show what is there."""
        self.grid.attach()
        self.canvas.add_draw_listener(self.refresh)
        self.element.bind("keydown", self._on_key)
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
        known = [dataset.name for dataset in before]
        new = [dataset for dataset in now if dataset.name not in known]
        if len(now) > len(before) and new:
            return new[-1]
        if self.dataset is None:
            return now[-1]
        same = [dataset for dataset in now if dataset.name == self.dataset.name]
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
        self._name_field.style.display = "none"
        self._show_names()
        self._tools.style.display = "flex" if dataset is not None else "none"
        self._empty.style.display = "none" if dataset is not None else "block"
        self._grid_element.style.display = "block" if dataset is not None else "none"
        if is_other:
            self.grid.scroll_to_start()
        self.grid.show(dataset.table if dataset is not None else None)
        if dataset is not None:
            self._comma.checked = dataset.table.decimal == COMMA
            self._show_first_row_button(dataset.table)

    def _show_names(self) -> None:
        """A button for each dataset; built again only when the names or the choice changed."""
        chosen = self.dataset.name if self.dataset is not None else ""
        wanted = "\n".join([chosen, *(dataset.name for dataset in self._datasets)])
        if self._names.attrs.get("data-shown") == wanted:
            return
        self._names.attrs["data-shown"] = wanted
        self._names.clear()
        for dataset in self._datasets:
            button = _button(dataset.name, "", self._chooser(dataset.name), "data-name")
            button.attrs["aria-pressed"] = "true" if dataset.name == chosen else "false"
            self._names <= button
        self._names <= _button("+ New table", "An empty table to type or paste into", self.add_empty, "data-new")

    def _show_first_row_button(self, table: Table) -> None:
        has_names = table.headings != default_headings(table.rows(0, 1) or [table.headings], table.decimal)
        text = _NAMES_TO_FIRST_ROW if has_names or not table.row_count else _USE_FIRST_ROW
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

    # ------------------------------------------------------------------
    # Edits of the table
    # ------------------------------------------------------------------
    def set_cell(self, row: int, column: int, text: str) -> bool:
        def edit(table: Table) -> Table:
            if row < table.row_count:
                return table.with_cells({(row, column): text})
            return table.with_rows_added([[text if index == column else "" for index in range(len(table.columns))]])

        return self._change(edit)

    def paste_block(self, row: int, column: int, block: List[List[str]]) -> bool:
        return self._change(lambda table: table.with_block(row, column, block))

    def rename_column(self, column: int, heading: str) -> bool:
        return self._change(lambda table: table.with_headings({column: heading}))

    def add_column(self) -> bool:
        def edit(table: Table) -> Table:
            return table.with_column(unique_headings([*table.headings, ""])[-1], [""] * table.row_count)

        return self._change(edit)

    def delete_row(self, row: int) -> bool:
        return self._change(lambda table: table.without_rows([row]))

    def delete_column(self, column: int) -> bool:
        return self._change(lambda table: table.without_columns([column]))

    def swap_first_row(self) -> None:
        """The first row becomes the names of the columns, or the names the first row."""
        use_first_row = self._first_row.text == _USE_FIRST_ROW
        self._change(with_first_row_as_headings if use_first_row else with_headings_as_first_row)

    def set_decimal_comma(self, comma: bool) -> None:
        if not self._change(lambda table: table.with_decimal(COMMA if comma else POINT)) and self.dataset is not None:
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
            self.manager.replace(dataset, edited)
        except ValueError as exc:
            self.note(sentence(exc))
            return False
        self.note(" ".join(sentence(text) for text in columns_that_became_text(dataset.table, edited)))
        self.refresh()
        return True

    def _refuses(self) -> bool:
        if self._is_locked():
            self.note(LOCKED)
            return True
        return False

    # ------------------------------------------------------------------
    # Datasets as a whole
    # ------------------------------------------------------------------
    def add_empty(self) -> None:
        if self._refuses():
            return
        name = free_dataset_name("data", [dataset.name for dataset in self.manager.datasets])
        self.manager.add(name, table_of(["x", "y"], []))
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
        if self._refuses():
            return
        self.grid.close_editor()
        before = self._datasets
        done = self.canvas.undo()
        self.refresh()
        if not done:
            self.note("There is nothing to undo.")
        elif before is self._datasets:
            self.note("The last change was not in the tables but on the canvas; it is undone.")
        else:
            self.note("")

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

    def _keep_name(self, is_leaving: bool = False) -> None:
        """Give the dataset the name typed; one that cannot be used stays in the field until it is left."""
        if self._name_field.style.display == "none" or self.dataset is None:
            return
        name = str(self._name_field.value).strip()
        if name != self.dataset.name:
            if self._refuses():
                return
            others = [dataset.name for dataset in self.manager.datasets if dataset is not self.dataset]
            try:
                renamed = self.manager.replace(self.dataset, self.dataset.table, check_dataset_name(name, others))
            except ValueError as exc:
                self.note(sentence(exc))
                if is_leaving:
                    self._name_field.style.display = "none"
                return
            self.refresh()
            self.choose(renamed.name)
        self.note("")
        self._name_field.style.display = "none"

    # ------------------------------------------------------------------
    # The table over the whole app
    # ------------------------------------------------------------------
    @property
    def is_large(self) -> bool:
        return bool(self.element.classList.contains("large"))

    def toggle_large(self) -> None:
        self.element.classList.toggle("large")
        self._enlarge.text = "Back" if self.is_large else "Enlarge"

    def _on_key(self, event: Any) -> None:
        if event.key == "Escape" and self.is_large:
            self.toggle_large()


def sentence(message: Any) -> str:
    """A message of the managers as a sentence."""
    text = str(message)
    text = text[:1].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else f"{text}."


def _button(text: str, title: str, on_click: Callable[[], None], extra_class: str = "") -> Any:
    button = html.BUTTON(text, type="button", Class=f"data-button {extra_class}".strip(), title=title)
    button.bind("click", lambda _event: on_click())
    return button
