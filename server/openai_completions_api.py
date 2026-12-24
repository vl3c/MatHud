"""
MatHud OpenAI Chat Completions API

Chat Completions API implementation for OpenAI-compatible endpoints
(OpenRouter and the local providers build on it).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Generator
from typing import Any, Dict, Optional

from server.replies.chat_stream_reader import ChatStreamReader
from server.openai_api_base import OpenAIAPIBase
from server.replies.reasoning_details import normalize_reasoning_details
from server.response_metrics import (
    ResponseMetricsTracker,
    create_stream_requesting_usage,
    record_chat_completions_usage,
)
from server.replies.stream_events import StreamEvent, close_stream
from server.replies.streamed_reply import ReplyOutcome, StreamedReply
from server.replies.tool_calls import tool_calls_of_message

# Use the shared MatHud logger for file logging
_logger = logging.getLogger("mathud")


class OpenAIChatCompletionsAPI(OpenAIAPIBase):
    """Chat Completions API for OpenAI-compatible endpoints; OpenRouter and the local providers subclass it.

    Every registered OpenAI model is a reasoning model served by the Responses API.
    """

    # After the finish reason only the usage chunk is still expected; stop reading
    # when it arrives, or after this many chunks without it.
    MAX_CHUNKS_AFTER_FINISH = 3
    # A stream that goes silent after the finish reason (no usage chunk, no end) is
    # closed after this many seconds instead of waiting for the HTTP read timeout.
    POST_FINISH_TIMEOUT_SECONDS = 5.0
    # Providers that set this read their streams to the end instead.
    READS_PAST_FINISH = False

    # Providers that set this keep the response's reasoning_details on the stored
    # assistant message, so the requests of the same tool-call loop send them back
    # unchanged (Gemini 3 via OpenRouter needs its thought signatures after a tool
    # call). A new user prompt drops them from earlier turns.
    PRESERVE_REASONING_DETAILS = False

    # False once the server rejected stream_options (see create_stream_requesting_usage).
    _stream_usage_supported = True

    def _request_options(self) -> Dict[str, Any]:
        """The tools and sampling parameters sent with every request."""
        return {"tools": self.tools, "max_tokens": self.max_tokens}

    def _add_user_message(self, full_prompt: str) -> None:
        """Add the user message; it ends the use of earlier replies' reasoning_details."""
        if self.PRESERVE_REASONING_DETAILS:
            self._drop_past_reasoning_details()
        super()._add_user_message(full_prompt)

    def _drop_past_reasoning_details(self) -> None:
        """Remove reasoning_details from the assistant messages of earlier turns.

        They are only needed on the requests of the tool-call loop that produced
        them, so a new user prompt ends their use instead of resending them forever.
        """
        for message in self.messages:
            if message.get("role") == "assistant":
                message.pop("reasoning_details", None)

    # --- Whole replies ---

    def _request_whole_reply(self) -> Any:
        return self.client.chat.completions.create(
            model=self.model.id,
            messages=self.conversation.messages_for_request(self.model.has_vision),
            **self._request_options(),
        )

    def _record_usage(self, response: Any, metrics: ResponseMetricsTracker) -> None:
        record_chat_completions_usage(response, metrics)

    def _choice_of(self, response: Any) -> Any:
        return response.choices[0]

    def _store_choice(self, choice: Any) -> Any:
        """Add the reply to the history; the choice is returned as the API sent it."""
        message = choice.message
        outcome = ReplyOutcome(
            getattr(choice, "finish_reason", None) or "",
            tool_calls_of_message(getattr(message, "tool_calls", None)),
            history_fields=self._history_fields(getattr(message, "reasoning_details", None)),
        )
        self._store_outcome(getattr(message, "content", ""), outcome)
        return choice

    def _history_fields(self, reasoning_details: Any) -> Dict[str, Any]:
        """What the history keeps of a reply besides its text and tool calls."""
        details = normalize_reasoning_details(reasoning_details) if self.PRESERVE_REASONING_DETAILS else []
        return {"reasoning_details": details} if details else {}

    # --- Streamed replies ---

    def _read_stream(self, reply: StreamedReply, generation: int) -> Generator[StreamEvent, None, ReplyOutcome]:
        reader = ChatStreamReader(reply, self.PRESERVE_REASONING_DETAILS)
        chunks_after_finish = 0
        post_finish_watchdog: Optional[threading.Timer] = None
        stream: Any = None
        try:
            stream = self._open_stream()
            for chunk in self._events_while_current(stream, generation):
                has_usage = record_chat_completions_usage(chunk, reply.metrics)
                if reply.finish_reason is None or self.READS_PAST_FINISH:
                    yield from reader.read(chunk)
                else:
                    chunks_after_finish += 1
                if reply.finish_reason is None or self.READS_PAST_FINISH:
                    continue
                # Only the trailing usage chunk follows the finish reason. Stop once it
                # arrived (a proxy may never send [DONE]) or after a few chunks without it.
                if has_usage or chunks_after_finish >= self.MAX_CHUNKS_AFTER_FINISH:
                    break
                post_finish_watchdog = post_finish_watchdog or self._start_post_finish_watchdog(stream)
        except Exception as exc:
            if reply.finish_reason is None:
                raise
            # The answer was complete; only the trailing usage chunk was lost.
            _logger.warning(f"[{self.LOG_NAME}] Stream ended with an error after the finish reason: {exc}")
        finally:
            if post_finish_watchdog is not None:
                post_finish_watchdog.cancel()
            close_stream(stream)

        return ReplyOutcome(
            reply.finish_reason or "stop",
            reply.tool_calls.calls(),
            history_fields=self._history_fields(reader.reasoning_details),
        )

    def _open_stream(self) -> Any:
        stream, self._stream_usage_supported = create_stream_requesting_usage(
            self.client.chat.completions.create,
            self._stream_usage_supported,
            model=self.model.id,
            messages=self.conversation.messages_for_request(self.model.has_vision),
            stream=True,
            **self._request_options(),
        )
        return stream

    def _start_post_finish_watchdog(self, stream: Any) -> threading.Timer:
        """Close the stream if it is still open a few seconds after the finish reason."""
        watchdog = threading.Timer(self.POST_FINISH_TIMEOUT_SECONDS, close_stream, args=(stream,))
        watchdog.daemon = True
        watchdog.start()
        return watchdog
