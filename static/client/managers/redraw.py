"""Redrawing the canvas after a change."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from view.canvas import Canvas


def redraw_if_enabled(canvas: "Canvas") -> None:
    """Draw the canvas, unless drawing is switched off (tests, a restore that draws once at its end)."""
    if getattr(canvas, "draw_enabled", False):
        canvas.draw()
