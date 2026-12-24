"""A model's reply while it streams in, and how it ended."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from server.response_metrics import ResponseMetricsTracker
from server.replies.stream_events import StreamEvent, StreamHeartbeat
from server.replies.tool_calls import ToolCall, ToolCallAccumulator


class StreamedReply:
    """The text, tool calls and finish reason of a reply so far.

    Providers feed it what their stream brings; the ``add_*`` and ``beat`` methods
    yield the events the client gets for it and keep the request's metrics.
    """

    def __init__(self, metrics: ResponseMetricsTracker) -> None:
        self.metrics = metrics
        self.text = ""
        self.tool_calls = ToolCallAccumulator()
        self.finish_reason: Optional[str] = None
        self._heartbeat = StreamHeartbeat()

    def add_text(self, text: str) -> Iterator[StreamEvent]:
        """Text the user sees."""
        if not text:
            return
        self.metrics.mark_output("content")
        self.metrics.add_output_text(text)
        self.text += text
        yield {"type": "token", "text": text}
        self._heartbeat.text_sent()

    def add_hidden_reasoning(self, text: str) -> Iterator[StreamEvent]:
        """Reasoning text the user does not see: it only shows that the model is working."""
        if not text:
            return
        self.metrics.mark_output("reasoning")
        self.metrics.add_output_text(text)
        yield from self.beat()

    def beat(self, force: bool = False) -> Iterator[StreamEvent]:
        """An activity event for output the user does not see (see StreamHeartbeat)."""
        yield from self._heartbeat.beat(force=force)

    def beat_for_tool_call(self, force: bool = False) -> Iterator[StreamEvent]:
        """An activity event for a tool call being written; the client may say what is being prepared."""
        yield from self._heartbeat.beat(force=force, tool=self.tool_calls.latest_name())


@dataclass
class ReplyOutcome:
    """How a reply ended and which of its parts MatHud may use."""

    finish_reason: str
    tool_calls: List[ToolCall] = field(default_factory=list)  # as sent to the client
    note: str = ""  # shown to the user after the reply, kept out of the history; empty for a normal stop
    keep_text: bool = True  # whether the reply's text enters the history
    history_fields: Dict[str, Any] = field(default_factory=dict)  # what else the history's message keeps

    def note_after(self, text: str) -> str:
        """The text to append to a reply for the note, separated from any reply text."""
        if not self.note:
            return ""
        return f"\n\n{self.note}" if text else self.note
