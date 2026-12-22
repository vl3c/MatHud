"""A model's reply as the newline-delimited JSON events the client reads."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from typing import Any, Dict

from server.app_manager import JsonValue
from server.routes.message_turn import MessageTurn

_logger = logging.getLogger(__name__)

StreamEvent = Dict[str, JsonValue]

# The last event of a stream whose turn was abandoned (stopped, timed out, a new turn or
# a new conversation): a client still waiting ends the turn quietly.
ABANDONED_FINAL_EVENT: StreamEvent = {
    "type": "final",
    "ai_message": "",
    "ai_tool_calls": [],
    "finish_reason": "abandoned",
}


def event_line(event: Any) -> str:
    return json.dumps(event) + "\n"


class ReplyStream:
    """Relays a provider's events, with the server's log entries, and closes the reply."""

    def __init__(self, turn: MessageTurn) -> None:
        self._turn = turn
        self._app = turn.app

    def lines(self) -> Iterator[str]:
        self._app.model_requests.enter()
        stream: Any = None
        try:
            stream = self._turn.open_stream()
            # The client sends the turn back with a stop, so the stop only abandons this turn.
            yield event_line({"type": "turn", "turn": self._turn.token})
            yield from self._relay(stream)
        except Exception as exc:
            yield from self._failure_lines(exc)
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()  # the provider's own cleanup closes its model stream
            self._app.model_requests.leave()

    def _relay(self, stream: Iterator[Any]) -> Iterator[str]:
        for event in stream:
            if isinstance(event, dict) and event.get("finish_reason") == "abandoned":
                self._turn.record_metrics(event.get("metrics"))
                yield event_line(ABANDONED_FINAL_EVENT)
                return
            if self._turn.is_abandoned:
                _logger.info("Dropped the rest of a stream whose turn was stopped or conversation reset")
                yield event_line(ABANDONED_FINAL_EVENT)
                return
            yield from self._pending_log_lines()
            if isinstance(event, dict) and event.get("type") == "final":
                self._finish(event)
            yield event_line(event)

        yield from self._pending_log_lines()
        if self._turn.is_abandoned:
            # The provider stopped early without a final event: tell a client still waiting.
            yield event_line(ABANDONED_FINAL_EVENT)

    def _finish(self, event: Dict[str, Any]) -> None:
        """Log the final event and make its tool calls the ones the client may run."""
        if event.get("finish_reason") == "error":
            # The provider reported it (a provider or network failure).
            event.setdefault("error_source", "provider")
            self._turn.unload_tools_after_error()
        self._turn.record_metrics(event.get("metrics"))
        try:
            self._app.log_manager.log_ai_response(str(event.get("ai_message", "")))
            tool_calls = event.get("ai_tool_calls")
            if isinstance(tool_calls, list) and any(isinstance(call, dict) for call in tool_calls):
                event["ai_tool_calls"] = self._turn.prepare_tool_calls(tool_calls)
                self._app.log_manager.log_ai_tool_calls(event["ai_tool_calls"])
        except Exception:
            _logger.exception("Failed to log/filter final stream event")

    def _pending_log_lines(self) -> Iterator[str]:
        for log_entry in self._app.log_manager.get_pending_logs():
            yield event_line({"type": "log", **log_entry})

    def _failure_lines(self, exc: Exception) -> Iterator[str]:
        """The end of a stream an unhandled exception broke: an app bug, not the provider's failure."""
        self._report(f"Streaming exception: {exc}")
        self._turn.unload_tools_after_error()
        # Pending logs first, so the client sees them before the error
        yield from self._pending_log_lines()
        yield event_line(
            {
                "type": "final",
                "ai_message": f"Error: {exc}",
                "ai_tool_calls": [],
                "finish_reason": "error",
                "error_details": str(exc),
                "error_source": "server",
            }
        )

    def _report(self, message: str) -> None:
        _logger.error("%s", message)
        self._app.log_manager.log_error(message, source="routes")
