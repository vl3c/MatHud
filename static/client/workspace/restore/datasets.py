"""Puts saved datasets back."""

from __future__ import annotations

from typing import TYPE_CHECKING

from utils.data.table import Table
from workspace.restore.saved_item import SavedItem, item_args, item_name

if TYPE_CHECKING:
    from view.canvas import Canvas


def restore_dataset(canvas: "Canvas", item: SavedItem) -> None:
    """A dataset with its table, decimal mark and number of edits."""
    args = item_args(item)
    text, revision = args.get("table"), args.get("revision")
    if not isinstance(text, str):
        raise ValueError("its table is missing")
    table = Table.from_text(text, str(args.get("decimal", ".")))
    canvas.drawable_manager.dataset_manager.add(item_name(item), table, revision if isinstance(revision, int) else 0)
