"""
MatHud OpenAI API Base Module

Base class of every AI provider: its model, tools, conversation and request metrics.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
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
from server.response_metrics import ResponseMetrics, ResponseMetricsTracker
from server.stream_events import StreamEvent, stream_error_user_message
from server.workspace_chat import HistoryTurn

# Use the shared MatHud logger for file logging
_logger = logging.getLogger("mathud")

# Finish reasons whose tool calls the client runs (see AIInterface._should_run_tools).
# Tool calls of any other ending (e.g. partial calls of a "length" reply) are not
# stored, so no placeholder is left waiting for a result that never comes.
TOOL_CALL_FINISH_REASONS = frozenset({"tool_calls", "function_call"})


class OpenAIAPIBase:
    """Base class for AI providers.

    Subclasses choose the client, the default model and the system prompt's role by
    overriding ``_create_client``, ``_default_model`` and ``_system_role``.
    """

    # Canvas format and canvas-block token budget (None = unlimited) unless
    # MATHUD_CANVAS_FORMAT / MATHUD_CANVAS_BUDGET_TOKENS override them.
    DEFAULT_CANVAS_FORMAT: CanvasFormat = "text"
    DEFAULT_CANVAS_BUDGET_TOKENS: Optional[int] = 4000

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

    def create_chat_completion(self, full_prompt: str, generation: Optional[int] = None) -> Any:
        """Create a chat completion under ``generation`` (see ``Conversation.start_request``)."""
        raise NotImplementedError

    def create_chat_completion_stream(
        self, full_prompt: str, generation: Optional[int] = None
    ) -> Iterator[StreamEvent]:
        """Stream a chat completion under ``generation`` (see ``Conversation.start_request``)."""
        raise NotImplementedError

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

    def _stream_error_events(
        self, exc: Exception, default: str, streamed_text: str, metrics: ResponseMetricsTracker
    ) -> Iterator[StreamEvent]:
        """The closing events of a request that failed while streaming.

        The client shows ``ai_message`` only when no text was streamed, so after a partial
        reply the message is streamed too; otherwise the reply would look complete.
        """
        message = stream_error_user_message(exc, default)
        yield {"type": "token", "text": f"\n\n{message}" if streamed_text.strip() else "\n"}
        yield {
            "type": "final",
            "ai_message": message,
            "ai_tool_calls": [],
            "finish_reason": "error",
            "metrics": dict(self._finish_response_metrics(metrics, "error", 0, error=str(exc))),
        }

    def _abandoned_final_event(self, metrics: Optional[ResponseMetricsTracker] = None) -> StreamEvent:
        """The final event of a dropped reply: nothing to show or run (the request's metrics are kept)."""
        event: Dict[str, Any] = {"type": "final", "ai_message": "", "ai_tool_calls": [], "finish_reason": "abandoned"}
        if metrics is not None:
            event["metrics"] = dict(self._finish_response_metrics(metrics, "abandoned", 0))
        return event

    def _create_error_response(
        self,
        error_message: str = "I encountered an error processing your request. Please try again.",
    ) -> SimpleNamespace:
        """Create an error response that matches OpenAI's response structure."""
        return SimpleNamespace(message=SimpleNamespace(content=error_message, tool_calls=[]), finish_reason="error")
