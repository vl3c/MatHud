"""The tabs above the chat: Chat, and Data with the number of datasets.

The data panel lies over the chat history, which keeps its place and size below it: messages
that arrive meanwhile are typeset and scrolled as if they were in sight.
"""

from __future__ import annotations

from typing import Any

from browser import document


class ChatTabs:
    """Switches between the chat history and the data panel."""

    def __init__(self) -> None:
        self._chat_tab: Any = document["chat-tab"]
        self._data_tab: Any = document["data-tab"]
        self._chat: Any = document["chat-history"]
        self._panel: Any = document["data-panel"]

    def attach(self) -> "ChatTabs":
        self._chat_tab.bind("click", lambda _event: self.show_chat())
        self._data_tab.bind("click", lambda _event: self.show_data())
        for tab in (self._chat_tab, self._data_tab):
            tab.bind("keydown", self._on_key)
        self.show_chat()
        return self

    @property
    def is_data_shown(self) -> bool:
        return bool(self._panel.style.display != "none")

    def show_chat(self) -> None:
        self._show(data=False)

    def show_data(self) -> None:
        self._show(data=True)

    def set_count(self, count: int) -> None:
        self._data_tab.text = f"Data ({count})" if count else "Data"

    def _show(self, data: bool) -> None:
        self._panel.style.display = "flex" if data else "none"
        self._chat.inert = data
        for tab, is_chosen in ((self._chat_tab, not data), (self._data_tab, data)):
            tab.attrs["aria-selected"] = "true" if is_chosen else "false"
            tab.attrs["tabindex"] = "0" if is_chosen else "-1"

    def _on_key(self, event: Any) -> None:
        """The arrow keys move between tabs, as in other tab lists."""
        if event.key in ("ArrowLeft", "ArrowRight"):
            event.preventDefault()
            self._show(data=not self.is_data_shown)
            (self._data_tab if self.is_data_shown else self._chat_tab).focus()
