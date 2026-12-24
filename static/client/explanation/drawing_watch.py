"""Notices that the drawing, or its view, is no longer what an explanation was made for.

No browser imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Tuple

if TYPE_CHECKING:
    from view.canvas import Canvas


class DrawingWatch:
    """Remembers the drawing and the view of the moment it is made."""

    def __init__(self, canvas: "Canvas") -> None:
        self._canvas = canvas
        self._drawing = canvas.undo_redo_manager.drawing_signature()
        self._objects = self._list_objects()
        self.note_view()

    def is_drawing_changed(self) -> bool:
        """Whether an object or a slider is different now; undoing a change brings the same drawing back.

        While a slider is animated its value, and all that depends on it, changes with every frame.
        That is no reason to end an explanation, so only new, deleted and recoloured objects count then.
        """
        is_animating = self._canvas.drawable_manager.parameter_manager.animating
        signature = None if is_animating else self._canvas.undo_redo_manager.drawing_signature()
        if signature is None or self._drawing is None:
            return self._objects != self._list_objects()
        return bool(signature != self._drawing)

    def note_view(self) -> None:
        """Take the present view of the canvas as the one to compare with."""
        self._view = self._canvas.undo_redo_manager.view_signature()

    def is_view_changed(self) -> bool:
        return bool(self._view != self._canvas.undo_redo_manager.view_signature())

    def _list_objects(self) -> List[Tuple[Any, ...]]:
        return [
            (drawable.get_class_name(), drawable.name, getattr(drawable, "color", None))
            for drawable in self._canvas.get_drawables()
            if drawable.get_class_name() != "Dataset"
        ]
