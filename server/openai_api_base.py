"""
MatHud OpenAI API Base Module

Base class of every AI provider: its model, tools, conversation and request metrics.
"""

from __future__ import annotations

import logging
from collections.abc import Generator, Iterable, Iterator, Sequence
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from openai import OpenAI

from server.ai_model import AIModel
from server.canvas_state_formatter import CanvasFormat
from server.conversation.canvas_settings import CanvasSettings
from server.conversation.conversation import Conversation
from server.conversation.history_cleanup import MessageDict
from server.conversation.prompt_json import parse_prompt_json
from server.conversation.system_prompt import build_system_prompt
from server.conversation.tool_results import ToolResultWriter
from server.conversation.tool_set import ToolMode, ToolSet
from server.conversation.user_message import UserMessageBuilder
from server.env_config import get_api_key
from server.functions_definitions import FunctionDefinition
from server.response_metrics import ResponseMetrics, ResponseMetricsTracker, tool_call_argument_text
from server.replies.stream_events import StreamEvent, provider_error_text, stream_error_user_message
from server.replies.streamed_reply import ReplyOutcome, StreamedReply
from server.replies.tool_calls import ToolCall, assistant_message, tool_calls_for_client
from server.workspace_chat import HistoryTurn

# Use the shared MatHud logger for file logging
_logger = logging.getLogger("mathud")

# Finish reasons whose tool calls the client runs (see AIInterface._should_run_tools).
# Tool calls of any other ending (e.g. partial calls of a "length" reply) are not
# stored, so no placeholder is left waiting for a result that never comes.
TOOL_CALL_FINISH_REASONS = frozenset({"tool_calls", "function_call"})

# The provider read the request and refused it: malformed, too large, or with content it does not take
# (404: OpenRouter found no endpoint of the model that takes it).
REJECTED_REQUEST_STATUSES = ("400", "404", "413", "415", "422")

REQUEST_FAILED_MESSAGE = "I encountered an error processing your request. Please try again."


class OpenAIAPIBase:
    """Base class for AI providers.

    Subclasses choose the client, the default model and the system prompt's role by
    overriding ``_create_client``, ``_default_model`` and ``_system_role``, and talk to
    their API in ``_request_whole_reply`` / ``_store_choice`` (whole replies) and
    ``_read_stream`` (streamed ones).
    """

    # Canvas format and canvas-block token budget (None = unlimited) unless
    # MATHUD_CANVAS_FORMAT / MATHUD_CANVAS_BUDGET_TOKENS override them.
    DEFAULT_CANVAS_FORMAT: CanvasFormat = "text"
    DEFAULT_CANVAS_BUDGET_TOKENS: Optional[int] = 4000

    LOG_NAME = "OpenAI API"
    METRICS_API = "chat_completions"  # the wire API named in the request metrics

    # Metrics of the most recent model request (see server/response_metrics.py).
    last_response_metrics: Optional[ResponseMetrics] = None

    def __init__(
        self,
        model: Optional[AIModel] = None,
        temperature: float = 0.2,
        tools: Optional[Sequence[FunctionDefinition]] = None,
        max_tokens: int = 16000,
        tool_mode: ToolMode = "full",
    ) -> None:
        """Initialize the client, the tools and an empty conversation.

        Args:
            model: AI model to use. Defaults to the provider's default model.
            temperature: Sampling temperature.
            tools: Custom tool definitions. Defaults to all FUNCTIONS.
            max_tokens: Maximum tokens in response.
            tool_mode: Tool mode - "full" for all tools, "search" for search_tools + essentials.
        """
        self.client = self._create_client()
        self.model: AIModel = model if model is not None else self._default_model()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.tool_set = ToolSet(tool_mode, tools)
        self.canvas_settings = CanvasSettings(self.DEFAULT_CANVAS_FORMAT, self.DEFAULT_CANVAS_BUDGET_TOKENS)
        self.conversation = Conversation(type(self).__name__, self._system_message())
        self.tool_results = ToolResultWriter(self.conversation, self.canvas_settings)
        self.user_message_builder = self._create_user_message_builder()

    # --- What providers differ in ---

    def _create_client(self) -> Any:
        """The client requests are sent with."""
        return OpenAI(api_key=self._initialize_api_key())

    @staticmethod
    def _initialize_api_key() -> str:
        """Initialize the OpenAI API key from environment or .env file.

        Returns a placeholder if the key is not found, allowing the application
        to start with other providers configured. Actual OpenAI API calls will
        fail with an authentication error in that case.
        """
        # required=False: OpenAI is the default provider but the app can start
        # without an OpenAI key when the user configures a third-party provider
        # (Anthropic, OpenRouter).  A missing key degrades gracefully — actual
        # OpenAI API calls will fail with an auth error at call time.
        api_key: str = get_api_key("OPENAI_API_KEY", required=False, fallback="")
        if not api_key:
            logging.getLogger("mathud").warning("OPENAI_API_KEY not found. OpenAI models will be unavailable.")
            return "not-configured"
        return api_key

    def _default_model(self) -> AIModel:
        return AIModel.get_default_model()

    def _system_role(self) -> str:
        """Role of the system prompt's message."""
        return "developer"

    def _system_message(self) -> Optional[MessageDict]:
        """The message that leads the history; None when the system prompt is sent another way."""
        return {"role": self._system_role(), "content": self._build_system_prompt()}

    def _create_user_message_builder(self) -> UserMessageBuilder:
        return UserMessageBuilder(self.conversation, self.canvas_settings)

    # --- Model and tools ---

    def get_model(self) -> AIModel:
        """Get the current AI model instance."""
        return self.model

    def set_model(self, identifier: str) -> None:
        """Set the AI model by identifier string."""
        if str(self.model) != identifier:
            self.model = AIModel.from_identifier(identifier)
            msg = f"API model updated to: {identifier}"
            print(msg)  # Console output
            _logger.info(msg)  # File logging

    @property
    def tools(self) -> Sequence[FunctionDefinition]:
        """The tools the next request sends."""
        return self.tool_set.tools

    def set_tool_mode(self, mode: ToolMode) -> None:
        """Set the tool mode ("full" or "search") and match the system prompt to it."""
        if self.tool_set.set_mode(mode):
            system_message = self.conversation.leading_system_message()
            if system_message is not None:
                system_message["content"] = self._build_system_prompt()

    def _build_system_prompt(self) -> str:
        """Return the system prompt, explaining search-first tool loading when it is active."""
        return build_system_prompt(self.canvas_settings.format, self.tool_set.is_search_first)

    # --- Conversation ---

    @property
    def messages(self) -> List[MessageDict]:
        """The conversation's message history."""
        return self.conversation.messages

    def reset_conversation(self) -> None:
        """Start a new conversation with the default tools."""
        with self.conversation.lock:
            self.tool_set.unload()
            self.conversation.reset(self._system_message())

    def restore_conversation(self, history: Sequence[HistoryTurn]) -> None:
        """Start over from restored plain-text turns (e.g. a chat loaded with a workspace)."""
        with self.conversation.lock:
            self.reset_conversation()
            self.conversation.add_turns(history)

    def _start_request(self, full_prompt: str, generation: Optional[int]) -> Optional[int]:
        """Add the prompt to the history for a request of ``generation``.

        Returns the request's generation, or None when it was abandoned already (see
        ``Conversation.start_request``).
        """
        return self.conversation.start_request(generation, lambda: self.add_prompt_to_history(full_prompt))

    def add_prompt_to_history(self, full_prompt: str) -> None:
        """Add the prompt to the history: the user message, or the tool results it answers."""
        prompt_json = parse_prompt_json(full_prompt)
        if prompt_json and prompt_json.get("tool_call_results"):
            self.tool_results.apply(prompt_json)
        else:
            self._add_user_message(full_prompt)

    def _add_user_message(self, full_prompt: str) -> None:
        self.conversation.add_user_message(self.user_message_builder.build(full_prompt))

    # --- Replies ---

    def _start_response_metrics(self, api: str, streamed: bool = True) -> ResponseMetricsTracker:
        """Start measuring one request to the model (see server/response_metrics.py)."""
        return ResponseMetricsTracker(
            provider=str(getattr(self.model, "provider", "") or ""),
            model=str(getattr(self.model, "id", "") or ""),
            api=api,
            streamed=streamed,
        )

    def _finish_response_metrics(
        self,
        tracker: ResponseMetricsTracker,
        finish_reason: Optional[str],
        tool_calls: int,
        error: Optional[str] = None,
    ) -> ResponseMetrics:
        """Close the request's metrics and keep them as ``last_response_metrics``."""
        metrics = tracker.finish(finish_reason, tool_calls, error=error)
        self.last_response_metrics = metrics
        return metrics

    def _abandoned_final_event(self, metrics: Optional[ResponseMetricsTracker] = None) -> StreamEvent:
        """The final event of a dropped reply: nothing to show or run (the request's metrics are kept)."""
        event: Dict[str, Any] = {"type": "final", "ai_message": "", "ai_tool_calls": [], "finish_reason": "abandoned"}
        if metrics is not None:
            event["metrics"] = dict(self._finish_response_metrics(metrics, "abandoned", 0))
        return event

    def store_reply(
        self, text: Optional[str], tool_calls: List[ToolCall], extra_fields: Optional[Dict[str, Any]] = None
    ) -> None:
        """Add a reply to the history, with a placeholder for the result of each of its tool calls."""
        self.conversation.add_reply({**assistant_message(text, tool_calls), **(extra_fields or {})})

    def _store_outcome(self, text: Optional[str], outcome: ReplyOutcome) -> None:
        """Add what the history keeps of a reply; the calls only when the client will run them."""
        runs_tools = outcome.finish_reason in TOOL_CALL_FINISH_REASONS
        self.store_reply(
            text if outcome.keep_text else "", outcome.tool_calls if runs_tools else [], outcome.history_fields
        )

    # --- Whole replies ---

    def create_chat_completion(self, full_prompt: str, generation: Optional[int] = None) -> Any:
        """Answer a prompt with a whole reply: a choice in the shape of OpenAI's Chat Completions API.

        ``generation`` is the one the route claimed for the request (see
        ``Conversation.start_request``).
        """
        claimed = self._start_request(full_prompt, generation)
        if claimed is None:
            return self._create_error_response()
        metrics = self._start_response_metrics(self.METRICS_API, streamed=False)

        try:
            response = self._request_whole_reply()
            self._record_usage(response, metrics)
            choice = self._choice_of(response)
        except Exception as exc:
            self._log_error(f"Error during API call: {provider_error_text(exc)}")
            self._finish_response_metrics(metrics, "error", 0, error=provider_error_text(exc))
            self._after_failed_request(exc, claimed)
            return self._create_error_response(stream_error_user_message(exc, REQUEST_FAILED_MESSAGE))

        with self.conversation.reply_guard(claimed) as current:
            if current:
                choice = self._store_choice(choice)
        if not current:
            self._finish_response_metrics(metrics, "abandoned", 0)
            return self._create_error_response()
        tool_calls = getattr(choice.message, "tool_calls", None) or []
        self._finish_response_metrics(metrics, getattr(choice, "finish_reason", None), len(tool_calls))
        return choice

    def _request_whole_reply(self) -> Any:
        """Send the history to the model and wait for its whole reply."""
        raise NotImplementedError

    def _record_usage(self, response: Any, metrics: ResponseMetricsTracker) -> None:
        """Feed a whole reply's token counts to its metrics."""
        raise NotImplementedError

    def _choice_of(self, response: Any) -> Any:
        """The part of the response that holds the reply."""
        return response

    def _store_choice(self, choice: Any) -> Any:
        """Add a whole reply to the history; returns it as a Chat Completions choice."""
        raise NotImplementedError

    def _create_error_response(
        self,
        error_message: str = REQUEST_FAILED_MESSAGE,
    ) -> SimpleNamespace:
        """Create an error response that matches OpenAI's response structure."""
        return SimpleNamespace(message=SimpleNamespace(content=error_message, tool_calls=[]), finish_reason="error")

    # --- Streamed replies ---

    def create_chat_completion_stream(
        self, full_prompt: str, generation: Optional[int] = None
    ) -> Iterator[StreamEvent]:
        """Answer a prompt with a stream of events, the last one of type "final".

        The prompt joins the history right away, under ``generation`` (the one the
        route claimed for the request; see ``Conversation.start_request``); the model
        is called once the returned stream is iterated. The final event carries the
        request's ``metrics`` (see server/response_metrics.py).
        """
        claimed = self._start_request(full_prompt, generation)
        if claimed is None:
            return iter([self._abandoned_final_event()])
        return self._stream_reply(claimed)

    def _stream_reply(self, generation: int) -> Iterator[StreamEvent]:
        """Stream the reply to the prepared history (see ``create_chat_completion_stream``)."""
        reply = StreamedReply(self._start_response_metrics(self.METRICS_API))
        try:
            outcome = yield from self._read_stream(reply, generation)
        except Exception as exc:
            self._log_error(f"Streaming exception: {provider_error_text(exc)}")
            self._after_failed_request(exc, generation)
            yield from self._error_events(exc, reply)
            return
        yield from self._closing_events(reply, outcome, generation)

    def _read_stream(self, reply: StreamedReply, generation: int) -> Generator[StreamEvent, None, ReplyOutcome]:
        """Request a stream and read it into ``reply``, yielding events; returns how the reply ended.

        Implementations iterate ``_events_while_current`` and close the stream when
        they end for any reason, also when the caller stops reading early: that makes
        the model stop generating.
        """
        raise NotImplementedError

    def _events_while_current(self, stream: Iterable[Any], generation: int) -> Iterator[Any]:
        """The stream's events, ending early once the request was abandoned."""
        for event in stream:
            if self.conversation.is_abandoned(generation):
                return
            yield event

    def _closing_events(self, reply: StreamedReply, outcome: ReplyOutcome, generation: int) -> Iterator[StreamEvent]:
        """Store the reply, then yield its note, if any, and the final event."""
        with self.conversation.reply_guard(generation) as current:
            if current:
                self._store_outcome(reply.text, outcome)
        if not current:
            yield self._abandoned_final_event(reply.metrics)
            return

        note = outcome.note_after(reply.text)
        if note:
            yield {"type": "token", "text": note}
        reply.metrics.add_output_text(tool_call_argument_text(reply.tool_calls.calls()))
        metrics = self._finish_response_metrics(reply.metrics, outcome.finish_reason, len(outcome.tool_calls))
        yield {
            "type": "final",
            "ai_message": reply.text + note,
            "ai_tool_calls": tool_calls_for_client(outcome.tool_calls),
            "finish_reason": outcome.finish_reason,
            "metrics": dict(metrics),
        }

    def _after_failed_request(self, exc: Exception, generation: int) -> None:
        """When the provider rejected the request itself, stop sending images from earlier messages with it."""
        # An error sent inside an open stream has no HTTP status, only a code: the status (OpenRouter)
        # or a name, such as OpenAI's invalid_image_format and image_too_large.
        status = str(getattr(exc, "status_code", None) or getattr(exc, "code", None))
        if status not in REJECTED_REQUEST_STATUSES and "image" not in status:
            return
        with self.conversation.lock:
            if not self.conversation.is_abandoned(generation):
                self.conversation.drop_images_carried_along()

    def _error_events(self, exc: Exception, reply: StreamedReply) -> Iterator[StreamEvent]:
        """The closing events of a request that failed while streaming.

        The client shows ``ai_message`` only when no text was streamed, so after a partial
        reply the message is streamed too; otherwise the reply would look complete.
        """
        message = stream_error_user_message(exc, REQUEST_FAILED_MESSAGE)
        yield {"type": "token", "text": f"\n\n{message}" if reply.text.strip() else "\n"}
        yield {
            "type": "final",
            "ai_message": message,
            "ai_tool_calls": [],
            "finish_reason": "error",
            "metrics": dict(self._finish_response_metrics(reply.metrics, "error", 0, error=provider_error_text(exc))),
        }

    def _log_error(self, text: str) -> None:
        message = f"[{self.LOG_NAME}] {text}"
        print(message)  # Console output
        _logger.error(message)  # File logging
