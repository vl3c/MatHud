"""
MatHud OpenAI Responses API

Responses API implementation for reasoning models (GPT-6 Sol/Astra/Luna, GPT-5.6 Sol).
Streams reasoning tokens during the thinking phase.
"""

from __future__ import annotations

import logging
from collections.abc import Generator, Iterator
from typing import Any, Dict, List, Optional

from server.collapsing_log import CollapsingLog
from server.openai_api_base import OpenAIAPIBase
from server.responses_input import responses_input, responses_tools
from server.replies.responses_stream_reader import ResponsesStreamReader
from server.replies.stream_events import StreamEvent, close_stream, provider_error_text
from server.replies.streamed_reply import ReplyOutcome, StreamedReply

# Use the shared MatHud logger for file logging
_logger = logging.getLogger("mathud")


class OpenAIResponsesAPI(OpenAIAPIBase):
    """OpenAI Responses API for reasoning models (GPT-6 Sol/Astra/Luna, GPT-5.6 Sol).

    Every request sends MatHud's own history rather than chaining responses with
    `previous_response_id`: OpenAI would keep every earlier turn server-side,
    including the old `<canvas>` blocks and images MatHud strips from its history.
    Requests are sent with `store=False` for the same reason: nothing reads them back.
    """

    LOG_NAME = "OpenAI Responses API"
    METRICS_API = "responses"

    def __init__(self) -> None:
        super().__init__()
        self._log = CollapsingLog(_logger)

    def create_response_stream(self, full_prompt: str, generation: Optional[int] = None) -> Iterator[StreamEvent]:
        """Stream a response, with the model's reasoning (see ``create_chat_completion_stream``)."""
        return self.create_chat_completion_stream(full_prompt, generation)

    def _read_stream(self, reply: StreamedReply, generation: int) -> Generator[StreamEvent, None, ReplyOutcome]:
        reader = ResponsesStreamReader(reply, self._log)
        stream: Any = None
        try:
            stream = self._create_api_stream_with_fallback()
            for event in self._events_while_current(stream, generation):
                yield from reader.read(event)
                if reader.is_finished:
                    break
        finally:
            self._log.flush()
            close_stream(stream)

        return self._outcome_of(reply)

    def _outcome_of(self, reply: StreamedReply) -> ReplyOutcome:
        """How the reply ended: a reply cut off before it finished may hold partial tool calls, so none run."""
        tool_calls = reply.tool_calls.calls()
        if reply.finish_reason in ("length", "content_filter"):
            note = self._cut_off_note(reply.finish_reason, len(tool_calls))
            return ReplyOutcome(reply.finish_reason, note=note)
        return ReplyOutcome("tool_calls" if tool_calls else reply.finish_reason or "stop", tool_calls)

    def _create_api_stream_with_fallback(self) -> Any:
        """Create API stream, falling back if some reasoning params are not supported.

        Notes:
        - Sends the full (stripped) history every time; responses are not chained.
        - Some models may not support `reasoning.summary`.
        - Every OpenAI model sets an explicit effort (GPT-6 Luna "low", the others "medium");
          GPT-6 Astra rejects effort "none".
        - If the API rejects a reasoning sub-parameter, retry with a reduced set of reasoning params.
        """
        input_messages = responses_input(self.messages)
        self._log.add(f"[Responses API] Final input has {len(input_messages)} messages")
        self._log.flush()

        base_kwargs: Dict[str, Any] = {
            "model": self.model.id,
            "input": input_messages,
            "tools": responses_tools(self.tools),
            "max_output_tokens": self.max_tokens,
            "stream": True,
            "store": False,
        }

        reasoning: Dict[str, Any] = {"summary": "detailed"}
        if getattr(self.model, "reasoning_effort", None):
            reasoning["effort"] = self.model.reasoning_effort

        reasoning_attempts: List[Optional[Dict[str, Any]]] = []
        if reasoning:
            reasoning_attempts.append(reasoning)
            if "effort" in reasoning and "summary" in reasoning:
                reasoning_attempts.append({"effort": reasoning["effort"]})
                reasoning_attempts.append({"summary": reasoning["summary"]})
            reasoning_attempts.append(None)

        last_exc: Optional[Exception] = None
        for attempt in reasoning_attempts:
            try:
                if attempt is None:
                    if "reasoning" in base_kwargs:
                        del base_kwargs["reasoning"]
                    return self.client.responses.create(**base_kwargs)

                base_kwargs["reasoning"] = attempt
                return self.client.responses.create(**base_kwargs)
            except Exception as exc:
                last_exc = exc
                error_text = provider_error_text(exc).lower()

                is_reasoning_param_error = (
                    ("reasoning.summary" in error_text)
                    or ("reasoning.effort" in error_text)
                    or ("unsupported_value" in error_text and "reasoning" in error_text)
                    or ("invalid_request_error" in error_text and "reasoning" in error_text)
                )
                if is_reasoning_param_error:
                    self._log.add(
                        f"[Responses API] Reasoning params rejected ({attempt}), retrying: {provider_error_text(exc)}"
                    )
                    continue
                raise

        raise last_exc if last_exc is not None else RuntimeError("Failed to create Responses API stream")

    def _cut_off_note(self, finish_reason: str, dropped_tool_calls: int) -> str:
        """The note telling the user why the reply stopped early."""
        if finish_reason == "content_filter":
            note = "The reply was stopped by the content filter."
        else:
            note = f"The reply was cut off at the {self.max_tokens}-token output limit."
        if dropped_tool_calls == 1:
            note += " 1 unfinished tool call was not run."
        elif dropped_tool_calls > 1:
            note += f" {dropped_tool_calls} unfinished tool calls were not run."
        _logger.warning("[Responses API] %s", note)
        return note
