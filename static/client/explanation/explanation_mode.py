"""Explanation mode: opens an explanation over the canvas, steps through it, switches it off and on.

The rule is that switching it off gives back the canvas exactly as it was. The mode draws a copy on a
stage of its own (``stage.py``) and never changes the canvas, its view, undo, the saved state or what
the model reads.

- **Off** hides the stage and keeps the step; **close** removes it.
- When the drawing changes while the explanation is on, it closes, so that the change can be seen.
  When only the view of the canvas changes, it switches off, for the same reason.
- Every visible change draws the canvas, so the mode looks for one shortly after a draw
  (``DrawingWatch``), not in each place that can cause one.
- When the drawing changes while the explanation is off, nothing happens until somebody switches it on
  again: then it is out of date, unless undo has brought the same drawing back.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Optional

from browser import document, window

from explanation.drawing_watch import DrawingWatch
from explanation.explanation import Explanation
from explanation.explanation_bar import ExplanationBar, SwitchOnButton
from explanation.explanation_keys import ExplanationKeys, is_writing_in
from explanation.mark_shapes import shapes_of
from explanation.player import Player
from explanation.scene_copy import SceneCopy
from explanation.stage import Stage
from explanation.stage_pointer import StagePointer

if TYPE_CHECKING:
    from view.canvas import Canvas
    from view.parameter_panel import ParameterPanel

# After a draw, so that the many draws of a batch of tools cost one comparison
_CHECK_DELAY_MS = 150
DRAWING_CHANGED = "the drawing changed"
_CLOSED_NOTICE = "The explanation closed because the drawing changed. Ask again to have it explained as it is now."
OUT_OF_DATE_NOTICE = "The drawing has changed since this explanation. Ask again to have it explained as it is now."


class ExplanationMode:
    """The explanation over one canvas; at most one is open.

    Attributes:
        explanation: The open one, also while it is switched off; None when there is none
        player: Its current step, and whether it is on
        closed_because: Why the last one closed by itself, "" when it was closed on purpose
        tell: Says something in the chat; connected once there is one
    """

    def __init__(
        self,
        canvas: "Canvas",
        slider_panel: Optional["ParameterPanel"] = None,
        container: Optional[Any] = None,
        later: Optional[Callable[[Callable[[], None], int], Any]] = None,
    ) -> None:
        self._canvas = canvas
        self._slider_panel = slider_panel
        self._container = container
        self._later = later or (lambda callback, delay_ms: window.setTimeout(callback, delay_ms))
        self.explanation: Optional[Explanation] = None
        self.player: Optional[Player] = None
        self.closed_because = ""
        self.tell: Callable[[str], None] = lambda _message: None
        self._scene: Optional[SceneCopy] = None
        self._stage: Optional[Stage] = None
        self._bar: Optional[ExplanationBar] = None
        self._pointer: Optional[StagePointer] = None
        self._keys: Optional[ExplanationKeys] = None
        self._switch_on_button: Optional[SwitchOnButton] = None
        self._watch: Optional[DrawingWatch] = None
        self._is_check_due = False
        canvas.add_draw_listener(self._on_draw)

    @property
    def is_on(self) -> bool:
        return self.player is not None and self.player.is_on

    @property
    def is_supported(self) -> bool:
        """Whether this browser can show one: the layers of the stage need the Canvas2D renderer."""
        return bool(self._canvas.get_renderer_mode() == "canvas2d")

    def open(self, explanation: Explanation) -> None:
        """Copy the drawing and show the first step; an open explanation makes way.

        Raises:
            ValueError: The canvas is drawn by the fallback renderer, or the explanation has no steps
        """
        if not self.is_supported:
            raise ValueError("Explanations need the Canvas2D renderer; this browser uses the SVG fallback.")
        if not explanation.steps:
            raise ValueError("An explanation needs at least one step.")
        self.close()
        # The mouse button comes up over the stage, where the canvas does not hear it
        self._canvas.dragging = False
        self._lock_sliders(True)
        try:
            self._watch = DrawingWatch(self._canvas)
            self._scene = SceneCopy(self._canvas.drawable_manager)
            self._stage = Stage(self._canvas, self._scene, self._container)
            self.explanation = explanation
            self.player = Player(len(explanation.steps))
            self._add_controls(explanation, self._stage)
            self._show_step()
        except Exception:
            self.close()
            raise

    def go_to(self, index: int) -> None:
        """Show a step, counted from 0."""
        if self.player is not None and self.player.is_on and self.player.go_to(index):
            self._show_step()

    def next(self) -> None:
        if self.player is not None:
            self.go_to(self.player.index + 1)

    def back(self) -> None:
        if self.player is not None:
            self.go_to(self.player.index - 1)

    def switch_off(self) -> None:
        """Show the canvas again, and keep the place in the explanation."""
        if self.player is None or self._stage is None or not self.player.is_on:
            return
        had_focus = self._stage.element.contains(document.activeElement)
        self.player.is_on = False
        self._stage.set_visible(False)
        self._lock_sliders(False)
        if self._switch_on_button is not None:
            self._switch_on_button.update()
            if had_focus:
                self._switch_on_button.element.focus()

    def switch_on(self) -> bool:
        """Show the explanation again where it was; False when it is closed or out of date."""
        if self.player is None or self._stage is None or self._watch is None:
            return False
        if self.player.is_on:
            return True
        if self.is_out_of_date():
            return False
        self._canvas.dragging = False
        self._watch.note_view()
        self.player.is_on = True
        self._stage.set_visible(True)
        self._lock_sliders(True)
        if self._switch_on_button is not None:
            self._switch_on_button.update()
        self._focus_bar()
        return True

    def is_out_of_date(self) -> bool:
        """Whether the drawing is no longer the one that is explained."""
        return self._watch is not None and self._watch.is_drawing_changed()

    def close(self, because: str = "") -> None:
        """Remove the explanation; the canvas is as it was."""
        for part in (self._pointer, self._keys):
            if part is not None:
                part.stop()
        for shown in (self._bar, self._stage, self._switch_on_button):
            if shown is not None:
                shown.remove()
        self._lock_sliders(False)
        self._pointer = self._keys = self._bar = self._switch_on_button = None
        self.explanation = None
        self.player = None
        self._scene = None
        self._stage = None
        self._watch = None
        self.closed_because = because

    def resize(self, width: float, height: float) -> None:
        """The canvas has a new size."""
        if self._stage is not None and self._bar is not None:
            self._stage.resize(width, height, self._bar.inset())

    def check_canvas(self) -> None:
        """Give way to a change of the canvas: close when the drawing changed, switch off when its view did."""
        if self._watch is None:
            return
        is_changed = self._watch.is_drawing_changed()
        if not self.is_on:
            return
        if is_changed:
            self.close(DRAWING_CHANGED)
            self.tell(_CLOSED_NOTICE)
        elif self._watch.is_view_changed():
            self.switch_off()

    def _on_draw(self) -> None:
        if self._watch is None or self._is_check_due:
            return
        if not self.is_on and not self._watch.follows_animation:
            return
        self._is_check_due = True
        self._later(self._run_due_check, _CHECK_DELAY_MS)

    def _run_due_check(self) -> None:
        self._is_check_due = False
        self.check_canvas()

    def _add_controls(self, explanation: Explanation, stage: Stage) -> None:
        self._bar = ExplanationBar(explanation, self, stage.element, self._refit)
        stage.bottom_inset = self._bar.inset()
        self._pointer = StagePointer(stage)
        self._keys = ExplanationKeys(self)
        container = self._container if self._container is not None else document["math-container"]
        self._switch_on_button = SwitchOnButton(self, container, self._switch_back_on)
        self._focus_bar()

    def _refit(self) -> None:
        if self._stage is not None and self._bar is not None:
            self._stage.refit(self._bar.inset())

    def _focus_bar(self) -> None:
        """Let the space bar and Enter press Next, unless somebody is writing."""
        if self._bar is not None and not is_writing_in(document.activeElement):
            self._bar.take_focus()

    def _switch_back_on(self) -> None:
        if not self.switch_on():
            self.close(DRAWING_CHANGED)
            self.tell(OUT_OF_DATE_NOTICE)

    def _show_step(self) -> None:
        if self.explanation is None or self.player is None or self._scene is None or self._stage is None:
            return
        if self._bar is not None:
            self._bar.show_step(self.player.index)
        step = self.explanation.steps[self.player.index]
        shapes = shapes_of(step, self._scene.drawables)
        marked = [drawable for shape in shapes for drawable in shape.objects_marked()]
        self._stage.show(self._scene.split(step, marked), shapes)

    def _lock_sliders(self, is_locked: bool) -> None:
        if self._slider_panel is not None:
            self._slider_panel.set_locked(is_locked)
