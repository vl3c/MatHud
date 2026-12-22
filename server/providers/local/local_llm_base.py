"""The base class of local LLM providers (llama.cpp and others with an OpenAI-compatible API)."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Generator, Sequence
from typing import Any, Dict, List, Optional

from server.ai_model import AIModel
from server.canvas_state_formatter import CanvasFormat
from server.conversation.tool_set import get_configured_tool_mode
from server.functions_definitions import FunctionDefinition
from server.openai_completions_api import OpenAIChatCompletionsAPI
from server.providers.local.plain_text_message import PlainTextMessageBuilder
from server.providers.local.reasoning_effort import DEFAULT_REASONING_EFFORT, get_configured_reasoning_effort
from server.providers.local.tool_support import supports_tools
from server.replies.stream_events import StreamEvent
from server.replies.streamed_reply import ReplyOutcome, StreamedReply
from server.replies.tool_calls import chat_choice, tool_calls_of_message, with_ids

_logger = logging.getLogger("mathud")


class LocalLLMBase(OpenAIChatCompletionsAPI, ABC):
    """Abstract base class for local LLM providers.

    Provides shared functionality for local providers using OpenAI-compatible APIs.
    Subclasses must implement server availability checking and model discovery.
    """

    # Local models have small contexts and tokenize digits one by one: always send
    # the compact text canvas, and trim large scenes harder than for cloud models.
    DEFAULT_CANVAS_FORMAT: CanvasFormat = "text"
    DEFAULT_CANVAS_BUDGET_TOKENS: Optional[int] = 1500

    # llama-server puts usage and timings on the last chunk, whose choices may be empty.
    READS_PAST_FINISH = True

    # Chat-template reasoning effort; None sends none (see MATHUD_LOCAL_REASONING_EFFORT).
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT

    def __init__(
        self,
        model: Optional[AIModel] = None,
        temperature: float = 0.2,
        tools: Optional[Sequence[FunctionDefinition]] = None,
        max_tokens: int = 16000,
    ) -> None:
        """Initialize local LLM provider.

        Args:
            model: AI model to use. Defaults to first available tool-capable model.
            temperature: Sampling temperature.
            tools: Custom tool definitions.
            max_tokens: Maximum tokens in response.
        """
        # Search mode by default, to avoid context overflow (MATHUD_TOOL_EXPOSURE=full exposes every tool)
        super().__init__(model, temperature, tools, max_tokens, get_configured_tool_mode())
        self.reasoning_effort = get_configured_reasoning_effort()

    def _create_client(self) -> Any:
        """The OpenAI client pointing to the local server."""
        from openai import OpenAI

        return OpenAI(
            api_key="local",  # Placeholder - local servers don't need keys
            base_url=f"{self._get_base_url()}/v1",
        )

    def _default_model(self) -> AIModel:
        """A placeholder, replaced once the server's model is known."""
        return AIModel.from_identifier("local-model")

    def _system_role(self) -> str:
        return "system"

    def _create_user_message_builder(self) -> PlainTextMessageBuilder:
        return PlainTextMessageBuilder(self.conversation, self.canvas_settings)

    @abstractmethod
    def _is_available(self) -> bool:
        """Check if the local server is running and accessible.

        Returns:
            True if the server responds to health checks
        """
        pass

    @abstractmethod
    def _discover_models(self) -> List[Dict[str, Any]]:
        """Query the server for available models.

        Returns:
            List of model info dicts with at least 'name' key
        """
        pass

    @abstractmethod
    def _get_base_url(self) -> str:
        """Get the server base URL (from env or default).

        Returns:
            The server base URL
        """
        pass

    def discover_models_with_tool_support(self) -> List[Dict[str, Any]]:
        """Discover models and filter to only those supporting tools.

        Filtering uses the ``TOOL_CAPABLE_MODEL_FAMILIES`` allowlist, which only
        recognises named model families. Providers whose model identifiers carry
        no family information should override this method.

        Returns:
            List of model info dicts for tool-capable models
        """
        try:
            all_models = self._discover_models()
        except Exception as e:
            _logger.warning(f"Failed to discover models: {e}")
            return []

        tool_capable = []
        for model_info in all_models:
            model_name = model_info.get("name", "")
            if supports_tools(model_name):
                tool_capable.append(model_info)

        _logger.info(f"Discovered {len(tool_capable)} tool-capable models out of {len(all_models)} total")
        return tool_capable

    def _completion_options(self) -> Dict[str, Any]:
        """Sampling and reasoning parameters sent with every chat completion request.

        The reasoning effort travels in ``chat_template_kwargs``, which llama-server
        passes to the model's chat template; templates that do not use the variable
        ignore it.
        """
        options: Dict[str, Any] = {"temperature": self.temperature, "max_tokens": self.max_tokens}
        if self.reasoning_effort is not None:
            options["extra_body"] = {"chat_template_kwargs": {"reasoning_effort": self.reasoning_effort}}
        return options

    def _request_options(self) -> Dict[str, Any]:
        """The tools and the sampling and reasoning parameters sent with every request."""
        return {"tools": list(self.tools) if self.tools else None, **self._completion_options()}

    def _store_choice(self, choice: Any) -> Any:
        """Add the reply to the history; returns it with an id for each tool call that will run."""
        message = choice.message
        text = message.content or ""
        # A reply cut off at the token limit may hold partial tool calls; none run.
        cut_off = getattr(choice, "finish_reason", None) == "length"
        tool_calls = [] if cut_off else with_ids(tool_calls_of_message(message.tool_calls))
        finish_reason = "length" if cut_off else ("tool_calls" if tool_calls else "stop")
        self._store_outcome(text, ReplyOutcome(finish_reason, tool_calls))
        return chat_choice(text, tool_calls, finish_reason)

    def _read_stream(self, reply: StreamedReply, generation: int) -> Generator[StreamEvent, None, ReplyOutcome]:
        outcome = yield from super()._read_stream(reply, generation)
        outcome.tool_calls = with_ids(outcome.tool_calls)
        return outcome
