"""
MatHud Anthropic API Provider

Anthropic Claude API implementation as a self-contained provider module.
Inherits shared functionality from OpenAIAPIBase for message history management.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Generator, Sequence
from typing import Any, Dict, List, Optional

from server.ai_model import AIModel
from server.conversation.tool_set import ToolMode
from server.env_config import get_api_key
from server.functions_definitions import FunctionDefinition
from server.openai_api_base import OpenAIAPIBase
from server.providers import PROVIDER_ANTHROPIC, ProviderRegistry
from server.providers.anthropic_messages import anthropic_messages, anthropic_tools
from server.providers.anthropic_stop import resolve_stop
from server.providers.anthropic_stream_reader import AnthropicStreamReader
from server.response_metrics import ResponseMetricsTracker, usage_from_anthropic
from server.replies.stream_events import StreamEvent
from server.replies.streamed_reply import ReplyOutcome, StreamedReply
from server.replies.tool_calls import ToolCall, chat_choice

_logger = logging.getLogger("mathud")

# Values the Messages API accepts for output_config.effort.
_EFFORT_LEVELS = frozenset({"low", "medium", "high", "xhigh", "max"})

# Streaming requests have no HTTP timeout concern, so they get more room than the
# non-streaming default: thinking tokens count toward max_tokens on adaptive-thinking models.
_STREAM_MAX_TOKENS = 32000

# Output-token ceilings for models that allow fewer than the 128K output tokens of
# the other current Claude models; request max_tokens is capped to them.
_MODEL_MAX_OUTPUT_TOKENS: Dict[str, int] = {"claude-haiku-4-5": 64000}


def _get_anthropic_api_key() -> str:
    """Get the Anthropic API key from environment."""
    # required=True (default): Anthropic is an explicitly opted-in provider,
    # so a missing key is a configuration error rather than a graceful fallback.
    return get_api_key("ANTHROPIC_API_KEY")


class AnthropicAPI(OpenAIAPIBase):
    """Anthropic Claude API provider.

    Converts OpenAI-style messages and tools to Anthropic format.
    Implements streaming with the same event interface as OpenAI providers.
    """

    LOG_NAME = "Anthropic API"
    METRICS_API = "anthropic_messages"

    def __init__(
        self,
        model: Optional[AIModel] = None,
        temperature: float = 0.2,
        tools: Optional[Sequence[FunctionDefinition]] = None,
        max_tokens: int = 16000,
        tool_mode: ToolMode = "full",
    ) -> None:
        """Initialize Anthropic API client.

        Args:
            model: AI model to use. Defaults to Claude Sonnet 5.
            temperature: Sampling temperature, sent only to models that accept it
                (Claude Haiku 4.5); see _apply_temperature.
            tools: Custom tool definitions.
            max_tokens: Maximum tokens in a non-streaming response. Thinking tokens count
                toward this limit on adaptive-thinking models. Streaming requests use at
                least _STREAM_MAX_TOKENS.
            tool_mode: Tool mode - "full" or "search".
        """
        super().__init__(model, temperature, tools, max_tokens, tool_mode)

    def _create_client(self) -> None:
        """Create the Anthropic client, kept in ``_anthropic_client``; there is no OpenAI client."""
        # Import anthropic here to avoid import errors if not installed
        try:
            import anthropic
        except ImportError as e:
            raise ImportError(
                "anthropic package is required for Anthropic provider. Install with: pip install anthropic"
            ) from e

        self._anthropic_client = anthropic.Anthropic(api_key=_get_anthropic_api_key())

    def _default_model(self) -> AIModel:
        return AIModel.from_identifier("claude-sonnet-5")

    def _system_message(self) -> None:
        """No message: Anthropic takes the system prompt as a request parameter (see _build_system_prompt)."""
        return None

    def _apply_temperature(self, request_kwargs: Dict[str, Any]) -> None:
        """Add the temperature parameter only for models that accept it.

        Adaptive-thinking Claude models (Claude Fable 5.1, Opus 5.5, Sonnet 5) reject
        the ``temperature`` sampling parameter with a 400 error. Those models are
        flagged ``is_reasoning_model`` in the registry, so only send ``temperature`` for
        non-reasoning models (e.g. Claude Haiku 4.5) that still support it.

        The anthropic SDK (1.0+) no longer takes sampling parameters as keyword
        arguments, so ``temperature`` goes into the request body via ``extra_body``.
        """
        if not self.model.is_reasoning_model:
            request_kwargs.setdefault("extra_body", {})["temperature"] = self.temperature

    def _apply_effort(self, request_kwargs: Dict[str, Any]) -> None:
        """Send the model's configured effort level as ``output_config.effort``.

        Thinking runs adaptive by default on Claude Fable 5.1, Opus 5.5 and Sonnet 5,
        so effort is the control for how much the model thinks. Models without a
        ``reasoning_effort`` in the registry (Claude Haiku 4.5, which rejects the
        parameter) get no ``output_config`` and keep the API default.
        """
        effort = self.model.reasoning_effort
        if not effort:
            return
        if effort not in _EFFORT_LEVELS:
            _logger.warning("[Anthropic API] Ignoring unsupported effort %r for model %s", effort, self.model.id)
            return
        request_kwargs["output_config"] = {"effort": effort}

    def _request_max_tokens(self, streaming: bool) -> int:
        """max_tokens for a request, capped to the model's output limit where known.

        Streaming requests get at least _STREAM_MAX_TOKENS; non-streaming ones keep
        ``self.max_tokens`` so they stay well within the SDK's HTTP timeout.
        """
        max_tokens = max(self.max_tokens, _STREAM_MAX_TOKENS) if streaming else self.max_tokens
        return min(max_tokens, _MODEL_MAX_OUTPUT_TOKENS.get(self.model.id, max_tokens))

    def _request_kwargs(self, streaming: bool) -> Dict[str, Any]:
        """The request for the prepared history."""
        kwargs: Dict[str, Any] = {
            "model": self.model.id,
            "max_tokens": self._request_max_tokens(streaming),
            "system": self._build_system_prompt(),
            "messages": anthropic_messages(self.messages),
        }
        self._apply_temperature(kwargs)
        self._apply_effort(kwargs)
        tools = anthropic_tools(self.tools)
        if tools:  # the API rejects an empty list
            kwargs["tools"] = tools
        return kwargs

    # --- Whole replies ---

    def _request_whole_reply(self) -> Any:
        return self._anthropic_client.messages.create(**self._request_kwargs(streaming=False))

    def _record_usage(self, response: Any, metrics: ResponseMetricsTracker) -> None:
        usage = getattr(response, "usage", None)
        if usage is not None:
            metrics.record_usage(usage_from_anthropic(usage))

    def _store_choice(self, choice: Any) -> Any:
        """Add an Anthropic message to the history; returns it as a Chat Completions choice."""
        text = "".join(block.text for block in choice.content if block.type == "text")
        tool_calls = [
            {"id": block.id, "function": {"name": block.name, "arguments": json.dumps(block.input)}}
            for block in choice.content
            if block.type == "tool_use"
        ]
        last_block = choice.content[-1] if choice.content else None
        outcome = resolve_stop(
            getattr(choice, "stop_reason", None),
            getattr(choice, "stop_details", None),
            tool_calls,
            getattr(last_block, "id", None) if getattr(last_block, "type", "") == "tool_use" else None,
            self._request_max_tokens(streaming=False),
            # A non-streamed reply cannot show whether its last tool call was finished.
            cut_off_known_unfinished=False,
        )
        self._store_outcome(text, outcome)
        return chat_choice(text + outcome.note_after(text), outcome.tool_calls, outcome.finish_reason)

    # --- Streamed replies ---

    def _read_stream(self, reply: StreamedReply, generation: int) -> Generator[StreamEvent, None, ReplyOutcome]:
        reader = AnthropicStreamReader(reply)
        request = self._request_kwargs(streaming=True)
        with self._anthropic_client.messages.stream(**request) as stream:  # leaving it closes the stream
            for event in self._events_while_current(stream, generation):
                yield from reader.read(event)
        return reader.outcome(request["max_tokens"])

    # --- History ---

    def store_reply(
        self, text: Optional[str], tool_calls: List[ToolCall], extra_fields: Optional[Dict[str, Any]] = None
    ) -> None:
        """Add a reply to the history.

        A reply with neither text nor tool calls (a thinking-only reply, a refusal, or a
        cut-off with no finished tool call) adds no message: the API rejects empty ones.
        """
        if text or tool_calls:
            super().store_reply(text, tool_calls, extra_fields)
        else:
            self.conversation.clean_up()

    def _store_outcome(self, text: Optional[str], outcome: ReplyOutcome) -> None:
        super()._store_outcome(text, outcome)
        if outcome.finish_reason == "refusal":
            self._drop_refused_user_message()

    def _drop_refused_user_message(self) -> None:
        """Remove the round a refusal answered, from the user's latest message on.

        The refused reply is not stored, so without this the user's next message would
        be merged into the refused one and likely declined again. A refusal in the
        middle of a tool round also drops that round's tool calls and results, so no
        tool_use is left without its reply and none of the refused context remains.
        """
        for index in range(len(self.messages) - 1, -1, -1):
            if self.messages[index].get("role") == "user":
                del self.messages[index:]
                self.conversation.forget_removed_images()
                return


# Self-register with provider registry
ProviderRegistry.register(PROVIDER_ANTHROPIC, AnthropicAPI)
