"""Panning and zooming the stage with the mouse, the wheel and fingers.

Only the stage's own view moves; the canvas below keeps its own.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Tuple

from browser import window

from constants import zoom_in_scale_factor, zoom_out_scale_factor

if TYPE_CHECKING:
    from explanation.stage import Stage

# After the last zoom event, as on the canvas: then slow plots are drawn in full again
_SETTLE_DELAY_MS = 80


class StagePointer:
    """One finger or the mouse button moves the view, two fingers and the wheel zoom it."""

    def __init__(self, stage: "Stage", request_frame: Optional[Callable[[Callable[..., None]], Any]] = None) -> None:
        self._stage = stage
        self._request_frame = request_frame or (lambda callback: window.requestAnimationFrame(callback))
        self._pointers: Dict[str, Tuple[float, float]] = {}
        self._is_draw_due = False
        self._is_zooming = False
        self._settle_timer: Any = None
        handlers = {
            "pointerdown": self._on_down,
            "pointermove": self._on_move,
            "pointerup": self._on_up,
            "pointercancel": self._on_up,
            "wheel": self._on_wheel,
        }
        for event, handler in handlers.items():
            stage.element.bind(event, handler)

    def stop(self) -> None:
        """Draw nothing any more: the stage is gone."""
        window.clearTimeout(self._settle_timer)
        self._settle_timer = None
        self._pointers = {}
        self._is_draw_due = True  # so that no frame is asked for

    def _on_down(self, event: Any) -> None:
        if event.button != 0:
            return
        self._pointers[str(event.pointerId)] = self._place(event)
        try:
            self._stage.element.setPointerCapture(event.pointerId)
        except Exception:
            pass  # the pointer is already up again; the drag then ends at the edge of the stage

    def _on_move(self, event: Any) -> None:
        key = str(event.pointerId)
        if key not in self._pointers:
            return
        before = list(self._pointers.values())
        self._pointers[key] = self._place(event)
        after = list(self._pointers.values())
        if len(after) == 1:
            self._stage.pan(after[0][0] - before[0][0], after[0][1] - before[0][1])
            self._draw_soon()
        elif len(after) == 2:
            self._pinch(before, after)

    def _on_up(self, event: Any) -> None:
        self._pointers.pop(str(event.pointerId), None)

    def _on_wheel(self, event: Any) -> None:
        event.preventDefault()
        if event.deltaY == 0:
            return
        x, y = self._place(event)
        self._stage.zoom_at(x, y, zoom_in_scale_factor if event.deltaY < 0 else zoom_out_scale_factor)
        self._zoom_soon()

    def _pinch(self, before: Any, after: Any) -> None:
        """Keep the drawing under both fingers."""
        old_middle, new_middle = _middle(*before), _middle(*after)
        self._stage.pan(new_middle[0] - old_middle[0], new_middle[1] - old_middle[1])
        old_distance = _distance(*before)
        if old_distance > 0:
            self._stage.zoom_at(new_middle[0], new_middle[1], _distance(*after) / old_distance)
        self._zoom_soon()

    def _zoom_soon(self) -> None:
        self._is_zooming = True
        self._draw_soon()
        window.clearTimeout(self._settle_timer)
        self._settle_timer = window.setTimeout(self._settle, _SETTLE_DELAY_MS)

    def _draw_soon(self) -> None:
        """Draw once for each frame, however many events come."""
        if self._is_draw_due:
            return
        self._is_draw_due = True
        self._request_frame(self._draw)

    def _draw(self, _time: Any = None) -> None:
        if self._stage.is_removed:
            return
        self._is_draw_due = False
        self._stage.redraw(is_zooming=self._is_zooming)

    def _settle(self) -> None:
        self._is_zooming = False
        self._draw_soon()

    def _place(self, event: Any) -> Tuple[float, float]:
        rect = self._stage.element.getBoundingClientRect()
        return float(event.clientX - rect.left), float(event.clientY - rect.top)


def _middle(one: Tuple[float, float], other: Tuple[float, float]) -> Tuple[float, float]:
    return (one[0] + other[0]) / 2, (one[1] + other[1]) / 2


def _distance(one: Tuple[float, float], other: Tuple[float, float]) -> float:
    return math.sqrt((one[0] - other[0]) ** 2 + (one[1] - other[1]) ** 2)
