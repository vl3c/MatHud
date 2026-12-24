"""Reading the events of an Anthropic Messages API stream."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Optional

from server.providers.anthropic_stop import TRUNCATION_STOP_REASONS, resolve_stop
from server.response_metrics import usage_from_anthropic
from server.replies.stream_events import StreamEvent
from server.replies.streamed_reply import ReplyOutcome, StreamedReply

_THINKING_BLOCKS = ("thinking", "redacted_thinking")
_THINKING_DELTAS = ("thinking_delta", "signature_delta")


class AnthropicStreamReader:
    """Reads the events of a Messages API stream into a reply."""

    def __init__(self, reply: StreamedReply) -> None:
        self._reply = reply
        self._block_index = 0  # the latest content block
        self._open_tool_index: Optional[int] = None  # the tool call being written
        self._last_tool_id: Optional[str] = None  # the tool call in the latest content block, if it is one
        self._stop_reason: Optional[str] = None
        self._stop_details: Any = None

    def read(self, event: Any) -> Iterator[StreamEvent]:
        """Add an event to the reply, yielding the client's events for it."""
        event_type = getattr(event, "type", "")
        if event_type == "content_block_start":
            yield from self._start_block(getattr(event, "content_block", None))
        elif event_type == "content_block_delta":
            yield from self._read_delta(getattr(event, "delta", None))
        elif event_type == "content_block_stop":
            self._open_tool_index = None
        elif event_type == "message_start":
            self._record_usage(getattr(event, "message", None))
        elif event_type == "message_delta":
            self._record_usage(event)
            delta = getattr(event, "delta", None)
            self._stop_reason = getattr(delta, "stop_reason", None) or self._stop_reason
            self._stop_details = getattr(delta, "stop_details", None) or self._stop_details

    def _start_block(self, block: Any) -> Iterator[StreamEvent]:
        """A text, thinking or tool call block begins."""
        self._block_index += 1
        self._last_tool_id = None
        block_type = getattr(block, "type", "")
        if block_type in _THINKING_BLOCKS:
            self._reply.metrics.mark_output("reasoning")
            # The block may stay silent until it ends, so its start always counts
            yield from self._reply.beat(force=True)
        elif block_type == "tool_use":
            self._reply.metrics.mark_output("tool_call")
            self._open_tool_index = self._block_index
            self._last_tool_id = getattr(block, "id", "")
            self._reply.tool_calls.add(self._block_index, self._last_tool_id, getattr(block, "name", ""))
            yield from self._reply.beat_for_tool_call(force=True)

    def _read_delta(self, delta: Any) -> Iterator[StreamEvent]:
        """More text, thinking or tool call arguments of the open block."""
        delta_type = getattr(delta, "type", "")
        if delta_type == "text_delta":
            yield from self._reply.add_text(getattr(delta, "text", ""))
        elif delta_type in _THINKING_DELTAS:
            self._reply.metrics.mark_output("reasoning")
            yield from self._reply.beat()
        elif delta_type == "input_json_delta":
            self._reply.metrics.mark_output("tool_call")
            if self._open_tool_index is not None:
                self._reply.tool_calls.add(self._open_tool_index, arguments=getattr(delta, "partial_json", ""))
            yield from self._reply.beat_for_tool_call()

    def _record_usage(self, source: Any) -> None:
        usage = getattr(source, "usage", None)
        if usage is not None:
            self._reply.metrics.record_usage(usage_from_anthropic(usage))

    def outcome(self, max_tokens: int) -> ReplyOutcome:
        """How the reply ended, once the stream did."""
        if self._open_tool_index is not None and self._stop_reason not in TRUNCATION_STOP_REASONS:
            # Never finished; that of a truncated reply is dropped below and counted in the note.
            self._reply.tool_calls.discard(self._open_tool_index)
        return resolve_stop(
            self._stop_reason, self._stop_details, self._reply.tool_calls.calls(), self._last_tool_id, max_tokens
        )
