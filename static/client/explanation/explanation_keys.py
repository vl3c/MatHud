"""The keys of an open explanation: the arrows step, Escape goes back to the canvas.

They work wherever the keyboard focus is, except where somebody is writing: only an empty chat box
lets them through. A key that something else has used already (a menu that Escape closes) is left alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from browser import document

if TYPE_CHECKING:
    from explanation.explanation_mode import ExplanationMode

_CHAT_INPUT_ID = "chat-input"
_WRITING_TAGS = ("INPUT", "TEXTAREA", "SELECT")


class ExplanationKeys:
    """Listens on the page while an explanation is open."""

    def __init__(self, mode: "ExplanationMode") -> None:
        self._mode = mode
        document.bind("keydown", self.on_key)

    def stop(self) -> None:
        document.unbind("keydown", self.on_key)

    def on_key(self, event: Any) -> None:
        if not self._mode.is_on or event.defaultPrevented or is_writing_in(event.target):
            return
        if event.ctrlKey or event.altKey or event.metaKey or event.shiftKey:
            return
        actions = {"ArrowRight": self._mode.next, "ArrowLeft": self._mode.back, "Escape": self._mode.switch_off}
        action = actions.get(event.key)
        if action is not None:
            event.preventDefault()
            action()


def is_writing_in(element: Any) -> bool:
    """Whether keys pressed in an element belong to it: a field, but not an empty chat box."""
    if element is None:
        return False
    tag = str(getattr(element, "tagName", "") or "").upper()
    if getattr(element, "id", "") == _CHAT_INPUT_ID:
        return bool(element.value)
    return tag in _WRITING_TAGS or bool(getattr(element, "isContentEditable", False))
