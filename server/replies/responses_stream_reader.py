"""Reading the events of an OpenAI Responses API stream."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from server.collapsing_log import CollapsingLog
from server.response_metrics import usage_from_responses
from server.replies.stream_events import ProviderReportedError, StreamEvent
from server.replies.streamed_reply import StreamedReply

_TEXT_EVENTS = ("response.output_text.delta", "response.refusal.delta")  # a refusal is the reply then
_REASONING_EVENTS = ("response.reasoning_text.delta", "response.reasoning_summary_text.delta")


class ResponsesStreamReader:
    """Reads the events of a Responses API stream into a reply."""

    def __init__(self, reply: StreamedReply, log: CollapsingLog) -> None:
        self._reply = reply
        self._log = log
        self._reasoning_placeholder_sent = False
        self.is_finished = False  # whether the response ended; nothing that follows matters

    def read(self, event: Any) -> Iterator[StreamEvent]:
        """Add an event to the reply, yielding the client's events for it.

        Raises:
            ProviderReportedError: The event says that the response failed.
        """
        event_type = getattr(event, "type", None)
        self._log.add(f"[Responses API] Event type: {event_type}")

        if event_type in _TEXT_EVENTS:
            yield from self._reply.add_text(getattr(event, "delta", ""))
        elif event_type in _REASONING_EVENTS:
            self._reply.metrics.mark_output("reasoning")
            delta = getattr(event, "delta", "")
            if delta:
                yield {"type": "reasoning", "text": delta}
        elif event_type == "response.reasoning_summary_text.done":
            yield {"type": "reasoning", "text": "\n\n"}
        elif event_type == "response.output_item.added":
            yield from self._start_item(getattr(event, "item", None), getattr(event, "output_index", 0))
        elif event_type == "response.function_call_arguments.delta":
            self._reply.metrics.mark_output("tool_call")
            self._reply.tool_calls.add(
                getattr(event, "output_index", 0),
                call_id=getattr(event, "call_id", None),
                name=getattr(event, "name", None),
                arguments=getattr(event, "delta", ""),
            )
            yield from self._reply.beat_for_tool_call()
        elif event_type in ("response.failed", "error"):
            raise _reported_error(event)
        elif event_type in ("response.completed", "response.incomplete"):
            self._finish(getattr(event, "response", None))
        elif event_type == "response.done":
            self.is_finished = True

    def _start_item(self, item: Any, output_index: int) -> Iterator[StreamEvent]:
        """A reasoning or function call item begins."""
        item_type = getattr(item, "type", None)
        if item_type not in ("reasoning", "function_call"):
            return
        # Either may stay silent until it ends, so its start always counts
        if item_type == "reasoning":
            yield from self._reply.beat(force=True)
            self._reply.metrics.mark_output("reasoning")
            yield from self._start_reasoning(item)
        else:
            self._reply.metrics.mark_output("tool_call")
            self._reply.tool_calls.add(
                output_index, call_id=getattr(item, "call_id", None), name=getattr(item, "name", None)
            )
            yield from self._reply.beat_for_tool_call(force=True)

    def _start_reasoning(self, item: Any) -> Iterator[StreamEvent]:
        """The summaries the item starts with, or once per reply a placeholder."""
        summaries = getattr(item, "summary", None)
        if summaries:
            for summary in summaries:
                text = getattr(summary, "text", "")
                if text:
                    yield {"type": "reasoning", "text": text + "\n"}
        elif not self._reasoning_placeholder_sent:
            yield {"type": "reasoning", "text": "(Reasoning in progress...)\n"}
            self._reasoning_placeholder_sent = True

    def _finish(self, response: Any) -> None:
        """Read the finish reason, the usage and any tool calls not streamed from the completed response."""
        self.is_finished = True
        if not response:
            return
        self._reply.finish_reason = _finish_reason(response)
        usage = getattr(response, "usage", None)
        if usage is not None:
            self._reply.metrics.record_usage(usage_from_responses(usage))
        for index, item in enumerate(getattr(response, "output", None) or []):
            if getattr(item, "type", None) == "function_call":
                self._reply.tool_calls.add_if_missing(
                    index, getattr(item, "call_id", None), getattr(item, "name", None), getattr(item, "arguments", None)
                )


def _finish_reason(response: Any) -> str:
    """The response's status as a Chat Completions finish reason.

    An ``incomplete`` response was cut off: ``content_filter`` when the filter
    stopped it, otherwise ``length`` (output token limit).
    """
    status = getattr(response, "status", "completed")
    if status == "incomplete":
        reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
        return "content_filter" if reason == "content_filter" else "length"
    return {"completed": "stop", "requires_action": "tool_calls"}.get(status, status)


def _reported_error(event: Any) -> ProviderReportedError:
    """The failure a ``response.failed`` or ``error`` event reports, with its message (or code) as text."""
    error = getattr(getattr(event, "response", None), "error", None) or event
    code = getattr(error, "code", None)
    text = getattr(error, "message", None) or code
    return ProviderReportedError(
        str(text) if text else "the reply failed without a reason.", str(code) if code else None
    )
