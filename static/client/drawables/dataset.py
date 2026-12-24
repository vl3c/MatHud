"""A named table of data, which the statistics, fits and plots read by name.

A dataset is never drawn: the Data tab shows it, and the canvas text gives its columns with
their figures, never the whole table. It is stored with the drawings, so undo, workspaces and
delete_object carry it like any other object.

It never changes once built: an edit puts a new one in its place (``edited``), so undo copies
and the live canvas share it. Math only: no browser imports.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable

from drawables.drawable import Drawable
from utils.data.table import Table


class Dataset(Drawable):
    """A table with a name.

    Attributes:
        table: The columns and rows (utils/data/table.py).
        revision: How often it was edited; tells the model that a table it knows has changed.
    """

    def __init__(self, name: str, table: Table, revision: int = 0) -> None:
        super().__init__(name=name, is_renderable=False)
        self.table: Table = table
        self.revision: int = revision

    def get_class_name(self) -> str:
        return "Dataset"

    def edited(self, table: Table, name: str = "", revision: int = 0) -> "Dataset":
        """The dataset after an edit."""
        return Dataset(name or self.name, table, max(revision, self.revision + 1))

    def get_state(self) -> Dict[str, Any]:
        args: Dict[str, Any] = {"table": self.table.to_text(), "decimal": self.table.decimal}
        if self.revision:
            args["revision"] = self.revision
        return {"name": self.name, "args": args}

    def __deepcopy__(self, memo: Dict[int, Any]) -> "Dataset":
        """Itself: a dataset never changes."""
        return self

    def rotate(self, angle: float) -> None:
        """A table has no place."""


def check_dataset_name(name: Any, names_in_use: Iterable[str] = ()) -> str:
    """The name, if it can name a dataset.

    Raises:
        ValueError: It is not letters, digits and _ starting with a letter, or another dataset has it
    """
    text = str(name if name is not None else "").strip()
    if not _is_name(text):
        example = dataset_name_from(text)
        raise ValueError(
            f"'{text}' cannot name a dataset: use letters, digits and '_', starting with a letter, such as {example}"
        )
    if text.casefold() in [other.casefold() for other in names_in_use]:
        raise ValueError(f"there is already a dataset '{text}'; choose another name")
    return text


def dataset_name_from(text: str, default: str = "data") -> str:
    """A dataset name made from any text, such as the name of a file."""
    words = "".join([character if _fits_in_name(character) and character != "_" else " " for character in text]).split()
    name = "_".join(words)[:40].strip("_")
    if not name:
        return default
    return name if _is_name(name) else f"{default}_{name}"


def _is_name(text: str) -> bool:
    return text[:1].isidentifier() and text[0] != "_" and all(_fits_in_name(character) for character in text)


def _fits_in_name(character: str) -> bool:
    """A letter, digit or "_"; Brython's isalnum is slow and writes to the console."""
    return f"a{character}".isidentifier()


def free_dataset_name(wanted: str, names_in_use: Iterable[str]) -> str:
    """The name, or with a number after it when another dataset has it: heights_2."""
    used = {name.casefold() for name in names_in_use}
    name, number = wanted, 2
    while name.casefold() in used:
        name, number = f"{wanted}_{number}", number + 1
    return name
