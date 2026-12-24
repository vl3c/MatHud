"""Notices that the drawing, or its view, is no longer what an explanation was made for.

No browser imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Tuple

if TYPE_CHECKING:
    from view.canvas import Canvas


class DrawingWatch:
    """Remembers the drawing and the view of the moment it is made.

    Attributes:
        follows_animation: Whether a slider was animated then; asked again once it has stopped, the
            watch takes the drawing as it came to rest
    """

    def __init__(self, canvas: "Canvas") -> None:
        self._canvas = canvas
        self._note_drawing()
        self.note_view()

    def is_drawing_changed(self) -> bool:
        """Whether an object or a slider is different now; undoing a change brings the same drawing back.

        A slider that was already animated changes its value, and all that depends on it, with every
        frame. That is no reason to end an explanation, and neither is that it stops: only new, deleted
        and recoloured objects count. An animation that starts later is a change somebody wants to see.
        """
        is_animating = self._is_animating()
        if not self.follows_animation:
            return is_animating or self._is_different()
        if self._objects != self._list_objects():
            return True
        if not is_animating:
            self._note_drawing()  # at rest: from here on every change counts
        return False

    def note_view(self) -> None:
        """Take the present view of the canvas as the one to compare with."""
        self._view = self._canvas.undo_redo_manager.view_signature()

    def is_view_changed(self) -> bool:
        return bool(self._view != self._canvas.undo_redo_manager.view_signature())

    def _note_drawing(self) -> None:
        self.follows_animation = self._is_animating()
        self._drawing = self._canvas.undo_redo_manager.drawing_signature()
        self._objects = self._list_objects()

    def _is_different(self) -> bool:
        signature = self._canvas.undo_redo_manager.drawing_signature()
        if signature is None or self._drawing is None:
            return self._objects != self._list_objects()
        return bool(signature != self._drawing)

    def _is_animating(self) -> bool:
        return bool(self._canvas.drawable_manager.parameter_manager.animating)

    def _list_objects(self) -> List[Tuple[Any, ...]]:
        return [
            (drawable.get_class_name(), drawable.name, getattr(drawable, "color", None))
            for drawable in self._canvas.get_drawables()
            if drawable.get_class_name() != "Dataset"
        ]
