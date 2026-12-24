"""Data that a person brings: attached files and pasted tables become datasets.

- The paperclip takes CSV, TSV and text files besides images. Their bytes are read as UTF-8,
  else as UTF-16, else with the Windows code page of the browser's language, since that is what
  spreadsheets write.
- Text pasted into the message box becomes a dataset when it is a table of at least three rows
  with a column of numbers. Everything else is pasted as before.
- A table pasted while the Data tab is open, outside a field, becomes a dataset whatever it holds.

Each says in the chat what was added and how it was read, with buttons to look at the table, to
have the pasted text instead, or to replace the dataset whose name was already taken.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, List, Optional, Sequence, Tuple

from browser import document, window

from drawables.dataset import Dataset, dataset_name_from, free_dataset_name
from managers.dataset_manager import reading_note
from utils.data.table_text import ReadTable, has_series_of_numbers, read_block, read_table

if TYPE_CHECKING:
    from managers.dataset_manager import DatasetManager

TABLE_FILES = (".csv", ".tsv", ".txt")
_SPREADSHEET_FILES = (".xlsx", ".xls", ".xlsm", ".ods", ".numbers")
_LARGEST_FILE = 4_000_000  # bytes; the text of a table is limited again when it is read
_ROWS_OF_A_PASTED_TABLE = 3
_CENTRAL_EUROPEAN = ("ro", "hu", "pl", "cs", "sk", "sl", "hr", "bs", "sq")
_EDITABLE = ("INPUT", "TEXTAREA", "SELECT")
BUSY = "The AI is answering. Add the data when it is done."

Action = Tuple[str, Callable[[], None]]


class DataIntake:
    """Turns files and pasted text into datasets, and tells the person."""

    def __init__(
        self,
        manager: "DatasetManager",
        chat_input: Any,
        is_locked: Callable[[], bool],
        tell: Callable[[str, Sequence[Action]], None],
        show_dataset: Callable[[str], None],
        is_data_shown: Callable[[], bool],
    ) -> None:
        """
        Args:
            manager: Holds the datasets.
            chat_input: The message box.
            is_locked: Whether the AI is answering, when nothing may be added.
            tell: Prints a notice with buttons in the chat.
            show_dataset: Opens the Data tab at a dataset.
            is_data_shown: Whether the Data tab is open.
        """
        self.manager = manager
        self._chat_input = chat_input
        self._is_locked = is_locked
        self._tell = tell
        self._show_dataset = show_dataset
        self._is_data_shown = is_data_shown

    def attach(self) -> "DataIntake":
        self._chat_input.bind("paste", self._on_chat_paste)
        document.bind("paste", self._on_page_paste)
        return self

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------
    def add_files(self, files: Sequence[Any]) -> None:
        """Add a dataset for each file, and say why for one that is not taken."""
        for file in files:
            name = str(file.name)
            if name.lower().endswith(_SPREADSHEET_FILES):
                self._tell(
                    f"{name} is a spreadsheet file, which cannot be read. Save it as CSV and attach that, "
                    "or copy the cells and paste them here.",
                    [],
                )
            elif not name.lower().endswith(TABLE_FILES):
                self._tell(f"{name} was not attached: images and .csv, .tsv and .txt files can be.", [])
            elif int(file.size) > _LARGEST_FILE:
                self._tell(f"{name} is too large: {_LARGEST_FILE // 1_000_000} MB are possible.", [])
            else:
                self._read_file(file, name)

    def _read_file(self, file: Any, name: str) -> None:
        reader = window.FileReader.new()

        def on_load(_event: Any) -> None:
            self.add_text(decoded(window.Uint8Array.new(reader.result)), name.rsplit(".", 1)[0], source=name)

        def on_error(_event: Any) -> None:
            self._tell(f"{name} could not be read.", [])

        reader.onload = on_load
        reader.onerror = on_error
        reader.readAsArrayBuffer(file)

    # ------------------------------------------------------------------
    # Pasting
    # ------------------------------------------------------------------
    def _on_chat_paste(self, event: Any) -> None:
        text = _pasted_text(event)
        read = self._table_in(text)
        if read is None:
            return
        event.preventDefault()
        if self._is_locked():
            self._tell(BUSY, [])
            return
        dataset = self._add(read, "data", source="The table you pasted", pasted=text)
        if dataset is not None and str(self._chat_input.value).strip():
            self._insert(dataset.name)

    @staticmethod
    def _table_in(text: str) -> Optional[ReadTable]:
        """The table in a pasted text; None when it is rather text."""
        if text.count("\n") < _ROWS_OF_A_PASTED_TABLE - 1 and text.count("\r") < _ROWS_OF_A_PASTED_TABLE - 1:
            return None
        try:
            read = read_table(text, comma_locale=writes_decimal_comma())
        except ValueError:
            return None
        is_data = read.table.row_count >= _ROWS_OF_A_PASTED_TABLE and has_series_of_numbers(read.table)
        return read if is_data else None

    def _on_page_paste(self, event: Any) -> None:
        target = event.target
        if not self._is_data_shown() or str(getattr(target, "tagName", "")) in _EDITABLE:
            return
        text = _pasted_text(event)
        block = read_block(text)
        if len(block) > 1 or len(block[0]) > 1:
            event.preventDefault()
            self.add_text(text, "data", source="The table you pasted")

    def _insert(self, text: str) -> None:
        """Put text where the cursor is in the message box, apart from the words around it."""
        box = self._chat_input
        value = str(box.value)
        start, end = int(box.selectionStart), int(box.selectionEnd)
        before, after = value[:start], value[end:]
        text = f"{'' if not before or before.endswith(' ') else ' '}{text}"
        text = f"{text}{'' if not after or after.startswith(' ') else ' '}"
        box.value = f"{before}{text}{after}"
        box.setSelectionRange(start + len(text), start + len(text))

    # ------------------------------------------------------------------
    # Adding
    # ------------------------------------------------------------------
    def add_text(self, text: str, wanted_name: str, source: str) -> Optional[Dataset]:
        """A dataset from the text of a table; None, and a notice why, when it cannot be."""
        if self._is_locked():
            self._tell(BUSY, [])
            return None
        try:
            read = read_table(text, comma_locale=writes_decimal_comma())
        except ValueError as exc:
            self._tell(f"{source} was not added: {exc}.", [])
            return None
        return self._add(read, wanted_name, source)

    def _add(self, read: ReadTable, wanted_name: str, source: str, pasted: str = "") -> Optional[Dataset]:
        wanted = dataset_name_from(wanted_name)
        name = free_dataset_name(wanted, [dataset.name for dataset in self.manager.datasets])
        try:
            dataset = self.manager.add(name, read.table)
        except ValueError as exc:
            self._tell(f"{source} was not added: {exc}.", [])
            return None
        rows, columns = read.table.row_count, len(read.table.columns)
        size = f"{rows} {'row' if rows == 1 else 'rows'}, {columns} {'column' if columns == 1 else 'columns'}"
        actions: List[Action] = [("Open table", lambda: self._show_dataset(dataset.name))]
        if pasted:
            actions.append(("Keep as text", lambda: self._keep_as_text(dataset, pasted)))
        taken = self.manager.get_dataset(wanted) if name != wanted and not pasted else None
        if taken is not None:
            actions.append((f"Replace {taken.name}", lambda: self._replace(dataset, taken)))
        self._tell(f"{source} is now the dataset “{name}” ({size}). As it was read: {reading_note(read)}.", actions)
        return dataset

    def _keep_as_text(self, dataset: Dataset, text: str) -> None:
        """Take the dataset back and paste the text as the message box would have."""
        if not self._is_still_there(dataset):
            return
        self.manager.delete_dataset(dataset.name)
        value, line = str(self._chat_input.value), " ".join(text.split("\n")).strip()
        if dataset.name in value.split():
            self._chat_input.value = value.replace(dataset.name, line, 1)
        else:
            self._chat_input.value = f"{value} {line}".strip()
        self._chat_input.focus()

    def _replace(self, dataset: Dataset, taken: Dataset) -> None:
        """Put the new table in the place of the one whose name it was to have."""
        if self._is_still_there(dataset) and self._is_still_there(taken):
            self.manager.put_in_place_of(self._now(dataset), self._now(taken))
            self._tell(f"“{taken.name}” now holds the new table. Undo brings the one before back.", [])

    def _now(self, dataset: Dataset) -> Dataset:
        found = self.manager.get_dataset(dataset.name)
        return found if found is not None else dataset

    def _is_still_there(self, dataset: Dataset) -> bool:
        if self._is_locked():
            self._tell(BUSY, [])
            return False
        if not self.manager.has_dataset(dataset.name):
            self._tell(f"There is no dataset “{dataset.name}” any more.", [])
            return False
        return True


def _pasted_text(event: Any) -> str:
    data = getattr(event, "clipboardData", None)
    return str(data.getData("text/plain")) if data is not None else ""


def writes_decimal_comma() -> bool:
    """Whether the browser's language writes 1,5 for one and a half."""
    try:
        return "," in str(window.Intl.NumberFormat.new().format(1.5))
    except Exception:
        return False


def decoded(contents: Any) -> str:
    """The text in the bytes of a file (a Uint8Array)."""
    first = [int(contents[index]) for index in range(min(2, int(contents.length)))]
    if first == [0xFF, 0xFE] or first == [0xFE, 0xFF]:
        return _decode(contents, "utf-16le" if first == [0xFF, 0xFE] else "utf-16be")
    try:
        text = _decode(contents, "utf-8", is_strict=True)
        return text if "\0" not in text[:200] else _decode(contents, "utf-16le")
    except Exception:
        return _decode(contents, _windows_code_page())


def _decode(contents: Any, encoding: str, is_strict: bool = False) -> str:
    return str(window.TextDecoder.new(encoding, {"fatal": is_strict}).decode(contents))


def _windows_code_page() -> str:
    language = str(getattr(window.navigator, "language", "") or "").lower().split("-")[0]
    if language in _CENTRAL_EUROPEAN:
        return "windows-1250"
    return {"el": "windows-1253", "tr": "windows-1254", "ru": "windows-1251", "bg": "windows-1251"}.get(
        language, "windows-1252"
    )
