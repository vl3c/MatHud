"""
MatHud OpenAI Chat Completions API

Chat Completions API implementation for OpenAI-compatible endpoints
(OpenRouter builds on it). Inherits shared functionality from OpenAIAPIBase.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from static.openai_api_base import (
    TOOL_CALL_FINISH_REASONS,
    MessageDict,
    OpenAIAPIBase,
    StreamEvent,
    StreamHeartbeat,
)
from static.response_metrics import (
    create_stream_requesting_usage,
    reasoning_text_from_delta,
    record_chat_completions_usage,
    tool_call_argument_text,
)

# Use the shared MatHud logger for file logging
_logger = logging.getLogger("mathud")

# reasoning_details fields that arrive in fragments when streamed.
_REASONING_DETAIL_TEXT_FIELDS = ("text", "summary", "data")


def normalize_reasoning_details(value: Any) -> List[Dict[str, Any]]:
    """Return reasoning_details entries as plain dicts (SDK objects are dumped)."""
    if not isinstance(value, (list, tuple)):
        return []
    entries: List[Dict[str, Any]] = []
    for entry in value:
        if isinstance(entry, dict):
            entries.append(dict(entry))
            continue
        model_dump = getattr(entry, "model_dump", None)
        if callable(model_dump):
            dumped = model_dump()
            if isinstance(dumped, dict):
                entries.append(dumped)
    return entries


def accumulate_reasoning_details(chunk_entries: Any, accumulator: List[Dict[str, Any]]) -> None:
    """Merge streamed reasoning_details entries into ``accumulator``.

    Fragments that share an ``index`` and ``type`` (or have the index and no
    type) extend one entry: their text fields are concatenated and other fields
    (id, format, signature) are set once they arrive. Entries without an index
    are kept as they come.
    """
    for entry in normalize_reasoning_details(chunk_entries):
        target = _find_reasoning_detail(accumulator, entry)
        if target is None:
            accumulator.append(entry)
            continue
        for key, value in entry.items():
            if value is None:
                continue
            current = target.get(key)
            if key in _REASONING_DETAIL_TEXT_FIELDS and isinstance(value, str) and isinstance(current, str):
                target[key] = current + value
            else:
                target[key] = value


def _find_reasoning_detail(accumulator: List[Dict[str, Any]], entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Find the accumulated entry a streamed fragment belongs to, if any.

    A fragment without a ``type`` continues the latest entry with its index.
    """
    index = entry.get("index")
    if not isinstance(index, int):
        return None
    entry_type = entry.get("type")
    for existing in reversed(accumulator):
        if existing.get("index") == index and (entry_type is None or existing.get("type") == entry_type):
            return existing
    return None


class OpenAIChatCompletionsAPI(OpenAIAPIBase):
    """Chat Completions API for OpenAI-compatible endpoints; OpenRouter subclasses it.

    Every registered OpenAI model is a reasoning model served by the Responses API.
    """

    # After the finish reason only the usage chunk is still expected; stop reading
    # when it arrives, or after this many chunks without it.
    MAX_CHUNKS_AFTER_FINISH = 3
    # A stream that goes silent after the finish reason (no usage chunk, no end) is
    # closed after this many seconds instead of waiting for the HTTP read timeout.
    POST_FINISH_TIMEOUT_SECONDS = 5.0

    # Providers that set this keep the response's reasoning_details on the stored
    # assistant message, so the requests of the same tool-call loop send them back
    # unchanged (Gemini 3 via OpenRouter needs its thought signatures after a tool
    # call). A new user prompt drops them from earlier turns.
    PRESERVE_REASONING_DETAILS = False

    # False once the server rejected stream_options (see create_stream_requesting_usage).
    _stream_usage_supported = True

    def _create_assistant_message(self, response_message: Any, include_tool_calls: bool = True) -> MessageDict:
        """Create an assistant message from the API response message.

        ``include_tool_calls`` is False for a reply whose tool calls will not run.
        """
        content = getattr(response_message, "content", "")
        assistant_message: MessageDict = {
            "role": "assistant",
            "content": content,
        }

        if self.PRESERVE_REASONING_DETAILS:
            reasoning_details = normalize_reasoning_details(getattr(response_message, "reasoning_details", None))
            if reasoning_details:
                assistant_message["reasoning_details"] = reasoning_details

        tool_calls = getattr(response_message, "tool_calls", None)
        if tool_calls and include_tool_calls:
            assistant_message["tool_calls"] = [
                {
                    "id": getattr(tool_call, "id", None),
                    "type": "function",
                    "function": {
                        "name": getattr(getattr(tool_call, "function", None), "name", None),
                        "arguments": getattr(getattr(tool_call, "function", None), "arguments", None),
                    },
                }
                for tool_call in tool_calls
            ]
        elif content is None:
            assistant_message["content"] = ""  # null content is only valid alongside tool calls

        return assistant_message

    def create_chat_completion(self, full_prompt: str, generation: Optional[int] = None) -> Any:
        """Create chat completion with OpenAI API.

        ``generation`` is the one the route claimed for the request (see ``_start_request``).
        """
        claimed = self._start_request(generation, lambda: self._prepare_messages_for_request(full_prompt))
        if claimed is None:
            return self._create_error_response()
        generation = claimed
        metrics = self._start_response_metrics("chat_completions", streamed=False)

        try:
            response = self.client.chat.completions.create(
                model=self.model.id,
                messages=self._messages_for_request(),
                tools=self.tools,
                max_tokens=self.max_tokens,
            )
        except Exception as e:
            error_msg = f"Error during API call: {str(e)}"
            print(error_msg)  # Console output
            _logger.error(error_msg)  # File logging
            self._finish_response_metrics(metrics, "error", 0, error=str(e))
            return self._create_error_response()

        choice = response.choices[0]
        finish_reason = getattr(choice, "finish_reason", None)
        tool_calls = getattr(choice.message, "tool_calls", None)
        record_chat_completions_usage(response, metrics)
        self._finish_response_metrics(metrics, finish_reason, len(tool_calls or []))
        with self._reply_guard(generation) as current:
            if current:
                runs_tools = finish_reason in TOOL_CALL_FINISH_REASONS
                assistant_message = self._create_assistant_message(choice.message, include_tool_calls=runs_tools)
                self.messages.append(assistant_message)
                self._append_tool_messages(tool_calls if runs_tools else None)
                self._clean_conversation_history()
        if not current:
            return self._create_error_response()

        return choice

    def create_chat_completion_stream(
        self, full_prompt: str, generation: Optional[int] = None
    ) -> Iterator[StreamEvent]:
        """Stream chat completion tokens with OpenAI API.

        The prompt joins the history right away, under ``generation`` (the one the
        route claimed for the request; see ``_start_request``); the model is called
        once the returned stream is iterated. The final event carries the request's
        ``metrics`` (see static/response_metrics.py).
        """
        claimed = self._start_request(generation, lambda: self._prepare_messages_for_request(full_prompt))
        if claimed is None:
            return iter([self._abandoned_final_event()])
        return self._stream_chat_completion(claimed)

    def _stream_chat_completion(self, generation: int) -> Iterator[StreamEvent]:
        """Stream the reply to the prepared history (see ``create_chat_completion_stream``)."""
        accumulated_text = ""
        tool_calls_accumulator: Dict[int, Dict[str, Any]] = {}
        reasoning_details: List[Dict[str, Any]] = []
        finish_reason: Optional[str] = None
        chunks_after_finish = 0
        post_finish_watchdog: Optional[threading.Timer] = None
        metrics = self._start_response_metrics("chat_completions")
        heartbeat = StreamHeartbeat()
        stream: Any = None

        try:
            stream, self._stream_usage_supported = create_stream_requesting_usage(
                self.client.chat.completions.create,
                self._stream_usage_supported,
                model=self.model.id,
                messages=self._messages_for_request(),
                tools=self.tools,
                max_tokens=self.max_tokens,
                stream=True,
            )

            for chunk in stream:
                if self._drop_abandoned_reply(generation):
                    yield self._abandoned_final_event(metrics)
                    return
                has_usage = record_chat_completions_usage(chunk, metrics)
                if finish_reason is not None:
                    # Only the trailing usage chunk follows the finish reason. Stop once it
                    # arrived (a proxy may never send [DONE]) or after a few chunks without it.
                    chunks_after_finish += 1
                    if has_usage or chunks_after_finish >= self.MAX_CHUNKS_AFTER_FINISH:
                        self._close_stream(stream)
                        break
                    continue

                choice = self._extract_choice_from_chunk(chunk)
                if choice is None:
                    continue

                delta = self._extract_delta_from_choice(choice)
                reasoning_piece = reasoning_text_from_delta(delta)
                if reasoning_piece:
                    metrics.mark_output("reasoning")
                    metrics.add_output_text(reasoning_piece)
                    yield from heartbeat.beat()
                if self.PRESERVE_REASONING_DETAILS and delta is not None:
                    details = getattr(delta, "reasoning_details", None)
                    accumulate_reasoning_details(details, reasoning_details)
                    if details and not reasoning_piece:  # encrypted reasoning has no text
                        yield from heartbeat.beat()

                content_piece = self._extract_content_piece(delta)
                if content_piece:
                    metrics.mark_output("content")
                    metrics.add_output_text(content_piece)
                    accumulated_text += content_piece
                    yield {"type": "token", "text": content_piece}
                    heartbeat.text_sent()

                tool_calls_delta = self._extract_tool_calls_delta(delta)
                if tool_calls_delta:
                    metrics.mark_output("tool_call")
                    self._accumulate_tool_calls(tool_calls_delta, tool_calls_accumulator)
                    yield from heartbeat.beat()

                choice_finish_reason = getattr(choice, "finish_reason", None)
                if choice_finish_reason is not None:
                    finish_reason = choice_finish_reason
                    if has_usage:
                        self._close_stream(stream)
                        break
                    if post_finish_watchdog is None:
                        post_finish_watchdog = self._start_post_finish_watchdog(stream)

        except Exception as exc:
            if finish_reason is None:
                error_msg = f"[OpenAI API] Streaming exception: {exc}"
                print(error_msg)  # Console output
                _logger.error(error_msg)  # File logging
                yield from self._stream_error_events(
                    exc, "I encountered an error processing your request. Please try again.", accumulated_text, metrics
                )
                return
            # The answer was complete; only the trailing usage chunk was lost.
            _logger.warning(f"[OpenAI API] Stream ended with an error after the finish reason: {exc}")
        finally:
            if post_finish_watchdog is not None:
                post_finish_watchdog.cancel()
            # Also when the caller closes this generator early: the provider stops generating.
            if stream is not None:
                self._close_stream(stream)

        normalized_tool_calls = self._normalize_tool_calls(tool_calls_accumulator)
        resolved_finish_reason = finish_reason or "stop"
        stored_tool_calls = normalized_tool_calls if resolved_finish_reason in TOOL_CALL_FINISH_REASONS else []
        with self._reply_guard(generation) as current:
            if current:
                self._finalize_stream(accumulated_text, stored_tool_calls, reasoning_details)
        if not current:
            yield self._abandoned_final_event(metrics)
            return

        ai_tool_calls_json_ready = self._prepare_tool_calls_for_response(normalized_tool_calls)
        metrics.add_output_text(tool_call_argument_text(normalized_tool_calls))

        yield {
            "type": "final",
            "ai_message": accumulated_text,
            "ai_tool_calls": ai_tool_calls_json_ready,
            "finish_reason": resolved_finish_reason,
            "metrics": dict(
                self._finish_response_metrics(metrics, resolved_finish_reason, len(ai_tool_calls_json_ready))
            ),
        }

    def _start_post_finish_watchdog(self, stream: Any) -> threading.Timer:
        """Close the stream if it is still open a few seconds after the finish reason."""
        watchdog = threading.Timer(self.POST_FINISH_TIMEOUT_SECONDS, self._close_stream, args=(stream,))
        watchdog.daemon = True
        watchdog.start()
        return watchdog

    @staticmethod
    def _close_stream(stream: Any) -> None:
        """Release the HTTP response of a stream that is abandoned before its end."""
        close = getattr(stream, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:
                _logger.debug(f"[OpenAI API] Closing the stream failed: {exc}")

    def _prepare_messages_for_request(self, full_prompt: str) -> None:
        """Prepare conversation messages for a new request turn."""
        prompt_json = self._parse_prompt_json(full_prompt)
        if prompt_json and prompt_json.get("tool_call_results"):
            self._apply_tool_call_results(prompt_json)
            return

        if self.PRESERVE_REASONING_DETAILS:
            self._drop_past_reasoning_details()
        message_content = self._prepare_message_content(full_prompt)
        user_message: MessageDict = {"role": "user", "content": message_content}
        self.messages.append(user_message)

    def _drop_past_reasoning_details(self) -> None:
        """Remove reasoning_details from the assistant messages of earlier turns.

        They are only needed on the requests of the tool-call loop that produced
        them, so a new user prompt ends their use instead of resending them forever.
        """
        for message in self.messages:
            if message.get("role") == "assistant":
                message.pop("reasoning_details", None)

    def _extract_choice_from_chunk(self, chunk: Any) -> Optional[Any]:
        """Best-effort extraction of first choice from streaming chunk."""
        try:
            return chunk.choices[0]
        except Exception:
            return None

    def _extract_delta_from_choice(self, choice: Any) -> Optional[Any]:
        """Extract stream delta object, supporting both delta and message shapes."""
        delta = getattr(choice, "delta", None)
        if delta is None:
            delta = getattr(choice, "message", None)
        return delta

    def _extract_content_piece(self, delta: Optional[Any]) -> str:
        """Extract text token content from a stream delta."""
        if delta is None:
            return ""
        content_piece = getattr(delta, "content", None)
        if isinstance(content_piece, str):
            return content_piece
        return ""

    def _extract_tool_calls_delta(self, delta: Optional[Any]) -> Any:
        """Extract tool_calls delta payload from a stream delta."""
        if delta is None:
            return None
        return getattr(delta, "tool_calls", None)

    def _accumulate_tool_calls(self, tool_calls_delta: Any, accumulator: Dict[int, Dict[str, Any]]) -> None:
        """Accumulate streaming tool call deltas."""
        for tc in tool_calls_delta:
            try:
                self._accumulate_single_tool_call_delta(tc, accumulator)
            except Exception:
                continue

    def _accumulate_single_tool_call_delta(self, tc: Any, accumulator: Dict[int, Dict[str, Any]]) -> None:
        """Accumulate a single tool call delta into the accumulator."""
        index = self._extract_tool_call_delta_index(tc)
        entry = self._get_or_create_tool_call_entry(accumulator, index)

        tc_id = self._extract_tool_call_delta_id(tc)
        if tc_id is not None:
            entry["id"] = tc_id

        func = self._extract_tool_call_delta_function(tc)
        if func is None:
            return

        name_part = self._extract_function_name_part(func)
        if isinstance(name_part, str) and name_part:
            entry["function"]["name"] = name_part

        args_part = self._extract_function_arguments_part(func)
        if isinstance(args_part, str) and args_part:
            entry["function"]["arguments"] += args_part

    def _extract_tool_call_delta_index(self, tc: Any) -> int:
        """Extract tool call index, defaulting to 0."""
        index = getattr(tc, "index", None)
        if isinstance(tc, dict):
            index = tc.get("index", index)
        if isinstance(index, int):
            return index
        return 0

    def _get_or_create_tool_call_entry(
        self,
        accumulator: Dict[int, Dict[str, Any]],
        index: int,
    ) -> Dict[str, Any]:
        """Get/create accumulator entry for a tool call index."""
        return accumulator.setdefault(
            index,
            {"id": None, "function": {"name": "", "arguments": ""}},
        )

    def _extract_tool_call_delta_id(self, tc: Any) -> Optional[str]:
        """Extract tool call id from object or dict delta."""
        tc_id = getattr(tc, "id", None)
        if isinstance(tc, dict):
            tc_id = tc.get("id", tc_id)
        if isinstance(tc_id, str):
            return tc_id
        return None

    def _extract_tool_call_delta_function(self, tc: Any) -> Any:
        """Extract nested function payload from object or dict delta."""
        func = getattr(tc, "function", None)
        if isinstance(tc, dict):
            func = tc.get("function", func)
        return func

    def _extract_function_name_part(self, func: Any) -> Any:
        """Extract function name chunk from function payload."""
        name_part = getattr(func, "name", None)
        if isinstance(func, dict):
            name_part = func.get("name", name_part)
        return name_part

    def _extract_function_arguments_part(self, func: Any) -> Any:
        """Extract function arguments chunk from function payload."""
        args_part = getattr(func, "arguments", None)
        if isinstance(func, dict):
            args_part = func.get("arguments", args_part)
        return args_part

    def _normalize_tool_calls(self, accumulator: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Normalize accumulated tool calls into a list."""
        tool_calls_list = [accumulator[i] for i in sorted(accumulator)]
        normalized = []
        for tc in tool_calls_list:
            func = tc.get("function", {}) if isinstance(tc, dict) else {}
            normalized.append(
                {
                    "id": tc.get("id") if isinstance(tc, dict) else None,
                    "function": {
                        "name": func.get("name") if isinstance(func, dict) else None,
                        "arguments": func.get("arguments") if isinstance(func, dict) else None,
                    },
                }
            )
        return normalized

    def _finalize_stream(
        self,
        accumulated_text: str,
        normalized_tool_calls: List[Dict[str, Any]],
        reasoning_details: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Finalize the streaming response by updating messages."""
        assistant_message_like = SimpleNamespace(
            content=accumulated_text,
            reasoning_details=reasoning_details or None,
            tool_calls=[
                SimpleNamespace(
                    id=tc.get("id"),
                    function=SimpleNamespace(
                        name=tc.get("function", {}).get("name"),
                        arguments=tc.get("function", {}).get("arguments"),
                    ),
                )
                for tc in normalized_tool_calls
            ],
        )
        assistant_message = self._create_assistant_message(assistant_message_like)
        self.messages.append(assistant_message)

        self._append_tool_messages(
            [
                SimpleNamespace(
                    id=tc.get("id"),
                    function=SimpleNamespace(
                        name=tc.get("function", {}).get("name"),
                        arguments=tc.get("function", {}).get("arguments"),
                    ),
                )
                for tc in normalized_tool_calls
            ]
        )

        self._clean_conversation_history()

    def _prepare_tool_calls_for_response(self, normalized_tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Prepare tool calls for the final response."""
        import json as _json

        result = []
        for tc in normalized_tool_calls:
            func = tc.get("function", {}) if isinstance(tc, dict) else {}
            func_name = func.get("name") if isinstance(func, dict) else None
            func_args_raw = func.get("arguments") if isinstance(func, dict) else None
            try:
                func_args = _json.loads(func_args_raw) if func_args_raw else {}
            except Exception:
                func_args = {}
            result.append(
                {
                    "id": tc.get("id") if isinstance(tc, dict) else None,
                    "function_name": func_name or "",
                    "arguments": func_args,
                }
            )
        return result
