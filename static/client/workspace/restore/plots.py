"""Restores plots from a saved workspace, one restore function per kind (``plot_kinds.PLOT_KINDS``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

from managers.plot_kinds import PLOT_KINDS, PlotKind, build_saved_plot
from workspace.restore.saved_item import SavedItem

if TYPE_CHECKING:
    from view.canvas import Canvas

_MATERIALIZERS = {kind.class_name: kind.materialize for kind in PLOT_KINDS}


def plot_restorer(kind: PlotKind) -> Callable[["Canvas", SavedItem], None]:
    """The restore function for the plots saved in ``kind``'s bucket."""

    def restore_plot(canvas: "Canvas", item: SavedItem) -> None:
        plot, _ = build_saved_plot(kind, item)
        canvas.drawable_manager.drawables.add(plot)
        # Bars are derived from their plot and not saved. An item of the old "Plots" list can
        # come back as another class, so the class decides, not the list.
        materialize = _MATERIALIZERS.get(plot.get_class_name())
        if materialize:
            getattr(canvas.drawable_manager.statistics_manager, materialize)(plot)

    return restore_plot
