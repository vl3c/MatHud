"""Reading the chunks of a Chat Completions stream."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Dict, List

from server.replies.reasoning_details import accumulate_reasoning_details
from server.response_metrics import reasoning_text_from_delta
from server.replies.stream_events import StreamEvent
from server.replies.streamed_reply import StreamedReply


class ChatStreamReader:
    """Reads the chunks of a Chat Completions stream into a reply."""

    def __init__(self, reply: StreamedReply, keep_reasoning_details: bool = False) -> None:
        self._reply = reply
        self._keep_reasoning_details = keep_reasoning_details
        self.reasoning_details: List[Dict[str, Any]] = []

    def read(self, chunk: Any) -> Iterator[StreamEvent]:
        """Add a chunk to the reply, yielding the client's events for it (a chunk without a choice is skipped)."""
        choices = getattr(chunk, "choices", None)
        if not choices:
            return
        choice = choices[0]
        delta = getattr(choice, "delta", None) or getattr(choice, "message", None)
        if delta is not None:
            yield from self._read_delta(delta)
        self._reply.finish_reason = getattr(choice, "finish_reason", None) or self._reply.finish_reason

    def _read_delta(self, delta: Any) -> Iterator[StreamEvent]:
        reasoning = reasoning_text_from_delta(delta)
        yield from self._reply.add_hidden_reasoning(reasoning)
        if self._keep_reasoning_details:
            details = getattr(delta, "reasoning_details", None)
            accumulate_reasoning_details(details, self.reasoning_details)
            if details and not reasoning:  # encrypted reasoning has no text
                yield from self._reply.beat()

        content = getattr(delta, "content", None)
        if isinstance(content, str):
            yield from self._reply.add_text(content)

        tool_calls = getattr(delta, "tool_calls", None)
        if tool_calls:
            self._reply.metrics.mark_output("tool_call")
            self._reply.tool_calls.add_chat_deltas(tool_calls)
            yield from self._reply.beat_for_tool_call()
