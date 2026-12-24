"""The plots and fits on the canvas that were made from a dataset, and which are out of date.

Each keeps a ``DataSource`` (utils/data/column_values.py) in its attribute ``source``. They show
the data as it was when they were made; nothing redraws them on its own.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List

from managers.plot_kinds import PLOT_CLASS_NAMES

if TYPE_CHECKING:
    from drawables.dataset import Dataset
    from managers.drawables_container import DrawablesContainer


def drawn_from(drawables: "DrawablesContainer", dataset_name: str) -> List[Any]:
    """The plots and fitted functions made from the dataset."""
    found = []
    for class_name in ("Function", *PLOT_CLASS_NAMES):
        for drawable in drawables.get_by_class_name(class_name):
            source = getattr(drawable, "source", None)
            if source is not None and source.dataset == dataset_name:
                found.append(drawable)
    return found


def follow_names(drawables: "DrawablesContainer", old: "Dataset", new: "Dataset") -> None:
    """Keep the sources true when a dataset or its columns were renamed."""
    if old.name == new.name and old.table.headings == new.table.headings:
        return
    for drawable in drawn_from(drawables, old.name):
        drawable.source = drawable.source.after_renaming((old.name, old.table), (new.name, new.table))


def out_of_date(drawables: "DrawablesContainer", dataset: "Dataset") -> List[str]:
    """The names of the plots and fits that show the dataset as it was before a change."""
    tables: Dict[str, Any] = {dataset.name: dataset.table}
    return [d.name for d in drawn_from(drawables, dataset.name) if d.source.is_out_of_date(tables)]
