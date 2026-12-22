"""
MatHud Local LLM Provider Base Module

Provides the base infrastructure for local LLM providers (llama.cpp, LM Studio, etc.).
Implements shared functionality for tool capability detection and model discovery.
"""

from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from typing import Any, Dict, List, Optional, Set, Type

from server.ai_model import AIModel
from server.canvas_state_formatter import CanvasFormat
from server.conversation.tool_set import get_configured_tool_mode
from server.functions_definitions import FunctionDefinition
from server.openai_api_base import TOOL_CALL_FINISH_REASONS, OpenAIAPIBase
from server.providers.local.plain_text_message import PlainTextMessageBuilder
from server.response_metrics import (
    create_stream_requesting_usage,
    reasoning_text_from_delta,
    record_chat_completions_usage,
    tool_call_argument_text,
)
from server.stream_events import StreamEvent, StreamHeartbeat

_logger = logging.getLogger("mathud")

# Models verified to support native function calling
# These model families have tool calling support in their OpenAI-compatible APIs
TOOL_CAPABLE_MODEL_FAMILIES: Set[str] = {
    # OpenAI's open-weight model
    "gpt-oss",
    # Meta Llama 3.x family
    "llama3.1",
    "llama3.2",
    "llama3.3",
    # Qwen 2.5 family
    "qwen2.5",
    "qwen2.5-coder",
    # Mistral family
    "mistral",
    "mistral-nemo",
    "mixtral",
    # Cohere Command R
    "command-r",
    "command-r-plus",
    # NVIDIA
    "nemotron",
    # IBM Granite 3
    "granite3-dense",
    "granite3-moe",
}


# Reasoning effort sent to the server as the chat-template variable ``reasoning_effort``
# (``chat_template_kwargs``). Without it a reasoning model uses its template's default,
# which can mean thinking until the token limit on a trivial question. "default" omits
# the field for templates or servers that do not want it. There is no "none": omitting
# the field does not turn reasoning off.
REASONING_EFFORT_ENV = "MATHUD_LOCAL_REASONING_EFFORT"
REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max")
DEFAULT_REASONING_EFFORT = "medium"
_OMIT_REASONING_EFFORT = ("default",)
# Values MATHUD_LOCAL_REASONING_EFFORT accepts (the benchmark and scenario CLIs offer these).
REASONING_EFFORT_CHOICES = REASONING_EFFORTS + _OMIT_REASONING_EFFORT


def get_configured_reasoning_effort() -> Optional[str]:
    """Return the effort from MATHUD_LOCAL_REASONING_EFFORT (default "medium"), or None to send none."""
    raw = os.getenv(REASONING_EFFORT_ENV, "").strip().lower()
    if not raw:
        return DEFAULT_REASONING_EFFORT
    if raw in _OMIT_REASONING_EFFORT:
        return None
    if raw in REASONING_EFFORTS:
        return raw
    _logger.warning("Unknown %s value %r; using %r", REASONING_EFFORT_ENV, raw, DEFAULT_REASONING_EFFORT)
    return DEFAULT_REASONING_EFFORT


def _close_stream(stream: Any) -> None:
    """Release the HTTP response of a stream abandoned before its end."""
    close = getattr(stream, "close", None)
    if callable(close):
        try:
            close()
        except Exception as exc:
            _logger.debug(f"Closing the stream failed: {exc}")


def normalize_model_name(model_name: str) -> str:
    """Normalize a model name by extracting the base family name.

    Examples:
        'llama3.1:8b' -> 'llama3.1'
        'qwen2.5:7b-instruct' -> 'qwen2.5'
        'mistral:latest' -> 'mistral'

    Args:
        model_name: The full model name with optional tag

    Returns:
        The normalized base model name
    """
    # Remove tag suffix (after colon)
    base_name = model_name.split(":")[0].strip().lower()
    return base_name


def supports_tools(model_name: str) -> bool:
    """Check if a model supports native function calling.

    Args:
        model_name: The model name to check (can include tags like ':8b')

    Returns:
        True if the model family supports tool calling
    """
    base_name = normalize_model_name(model_name)

    # Check for exact match first
    if base_name in TOOL_CAPABLE_MODEL_FAMILIES:
        return True

    # Check if any tool-capable family is a prefix of the model name
    for family in TOOL_CAPABLE_MODEL_FAMILIES:
        if base_name.startswith(family):
            return True

    return False


class LocalProviderRegistry:
    """Registry for local LLM providers.

    Manages registration and discovery of local LLM backends like llama-server.
    """

    _providers: Dict[str, Type["LocalLLMBase"]] = {}

    @classmethod
    def register(cls, provider_name: str, provider_class: Type["LocalLLMBase"]) -> None:
        """Register a local LLM provider.

        Args:
            provider_name: Unique provider identifier (e.g., 'local_agent')
            provider_class: The provider class
        """
        cls._providers[provider_name] = provider_class
        _logger.info(f"Registered local provider: {provider_name}")

    @classmethod
    def get_provider_class(cls, provider_name: str) -> Optional[Type["LocalLLMBase"]]:
        """Get the provider class by name.

        Args:
            provider_name: The provider identifier

        Returns:
            The provider class, or None if not registered
        """
        return cls._providers.get(provider_name)

    @classmethod
    def is_provider_available(cls, provider_name: str) -> bool:
        """Check if a local provider is available (server running).

        Args:
            provider_name: The provider identifier

        Returns:
            True if the provider's server is accessible
        """
        provider_class = cls._providers.get(provider_name)
        if provider_class is None:
            return False

        try:
            # Create a temporary instance to check availability
            # We use a minimal init pattern here
            instance = object.__new__(provider_class)
            return instance._is_available()
        except Exception as e:
            _logger.debug(f"Provider {provider_name} availability check failed: {e}")
            return False

    @classmethod
    def get_available_providers(cls) -> List[str]:
        """Get list of available local providers.

        Returns:
            List of provider names with accessible servers
        """
        available = []
        for name in cls._providers:
            if cls.is_provider_available(name):
                available.append(name)
        return available

    @classmethod
    def get_registered_providers(cls) -> List[str]:
        """Get list of registered provider names.

        Returns:
            List of registered provider names
        """
        return list(cls._providers.keys())


class LocalLLMBase(OpenAIAPIBase, ABC):
    """Abstract base class for local LLM providers.

    Provides shared functionality for local providers using OpenAI-compatible APIs.
    Subclasses must implement server availability checking and model discovery.
    """

    # Local models have small contexts and tokenize digits one by one: always send
    # the compact text canvas, and trim large scenes harder than for cloud models.
    DEFAULT_CANVAS_FORMAT: CanvasFormat = "text"
    DEFAULT_CANVAS_BUDGET_TOKENS: Optional[int] = 1500

    # False once the server rejected stream_options (see create_stream_requesting_usage).
    _stream_usage_supported = True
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

    @abstractmethod
    def _get_provider_name(self) -> str:
        """Get the provider name for this local LLM.

        Returns:
            Provider name string (e.g., 'LocalAgent')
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

    def create_chat_completion(self, full_prompt: str, generation: Optional[int] = None) -> Any:
        """Create a chat completion using the local LLM.

        Args:
            full_prompt: The prompt JSON string
            generation: The generation the route claimed for the request (see ``_start_request``)

        Returns:
            Response choice object compatible with OpenAI format
        """
        claimed = self._start_request(full_prompt, generation)
        if claimed is None:
            return self._create_error_response()
        generation = claimed
        metrics = self._start_response_metrics("chat_completions", streamed=False)

        try:
            response = self.client.chat.completions.create(
                model=self.model.id,
                messages=self.conversation.messages_for_request(),
                tools=list(self.tools) if self.tools else None,
                **self._completion_options(),
            )
            choice = response.choices[0]
        except Exception as e:
            error_msg = f"[{self._get_provider_name()}] Error during API call: {e}"
            print(error_msg)
            _logger.error(error_msg)
            self._finish_response_metrics(metrics, "error", 0, error=str(e))
            return self._create_error_response()

        record_chat_completions_usage(response, metrics)
        with self.conversation.reply_guard(generation) as current:
            if current:
                # Process response and update history
                processed = self._process_response(choice)
        if not current:
            self._finish_response_metrics(metrics, "abandoned", 0)
            return self._create_error_response()
        tool_calls = getattr(processed.message, "tool_calls", None) or []
        self._finish_response_metrics(metrics, processed.finish_reason, len(tool_calls))
        return processed

    def create_chat_completion_stream(
        self, full_prompt: str, generation: Optional[int] = None
    ) -> Iterator[StreamEvent]:
        """Stream chat completion tokens from the local LLM.

        The prompt joins the history right away, under ``generation`` (the one the
        route claimed for the request; see ``_start_request``); the model is called
        once the returned stream is iterated.

        Args:
            full_prompt: The prompt JSON string
            generation: The generation the route claimed for the request

        Returns:
            Stream events with type 'token' or 'final'; the final event carries
            the request's ``metrics`` (see server/response_metrics.py), including
            llama-server ``timings`` when the server reports them.
        """
        claimed = self._start_request(full_prompt, generation)
        if claimed is None:
            return iter([self._abandoned_final_event()])
        return self._stream_chat_completion(claimed)

    def _stream_chat_completion(self, generation: int) -> Iterator[StreamEvent]:
        """Stream the reply to the prepared history (see ``create_chat_completion_stream``)."""
        accumulated_text = ""
        tool_calls: List[Dict[str, Any]] = []
        tool_call_deltas: Dict[int, Dict[str, Any]] = {}
        finish_reason: Optional[str] = None
        metrics = self._start_response_metrics("chat_completions")
        heartbeat = StreamHeartbeat()
        stream: Any = None

        try:
            stream, self._stream_usage_supported = create_stream_requesting_usage(
                self.client.chat.completions.create,
                self._stream_usage_supported,
                model=self.model.id,
                messages=self.conversation.messages_for_request(),
                tools=list(self.tools) if self.tools else None,
                **self._completion_options(),
                stream=True,
            )

            for chunk in stream:
                if self.conversation.drops_reply(generation):
                    # Stop generating for a turn nobody waits for any more (frees the server's slot).
                    yield self._abandoned_final_event(metrics)
                    return
                # llama-server puts usage and timings on the last chunk, whose choices may be empty.
                record_chat_completions_usage(chunk, metrics)
                if not chunk.choices:
                    continue

                delta = chunk.choices[0].delta
                chunk_finish = chunk.choices[0].finish_reason

                # Reasoning is not shown, but it is generated output (llama-server reasoning_content).
                reasoning_piece = reasoning_text_from_delta(delta)
                if reasoning_piece:
                    metrics.mark_output("reasoning")
                    metrics.add_output_text(reasoning_piece)
                    yield from heartbeat.beat()

                # Handle content tokens
                if delta.content:
                    metrics.mark_output("content")
                    metrics.add_output_text(delta.content)
                    accumulated_text += delta.content
                    yield {"type": "token", "text": delta.content}
                    heartbeat.text_sent()

                # Handle tool call deltas
                if delta.tool_calls:
                    metrics.mark_output("tool_call")
                    for tc_delta in delta.tool_calls:
                        idx = tc_delta.index
                        if idx not in tool_call_deltas:
                            tool_call_deltas[idx] = {
                                "id": tc_delta.id or "",
                                "function": {
                                    "name": "",
                                    "arguments": "",
                                },
                            }

                        tc = tool_call_deltas[idx]
                        if tc_delta.id:
                            tc["id"] = tc_delta.id
                        if tc_delta.function:
                            if tc_delta.function.name:
                                tc["function"]["name"] = tc_delta.function.name
                            if tc_delta.function.arguments:
                                tc["function"]["arguments"] += tc_delta.function.arguments
                    yield from heartbeat.beat()

                if chunk_finish:
                    finish_reason = chunk_finish

        except Exception as e:
            error_msg = f"[{self._get_provider_name()}] Streaming error: {e}"
            print(error_msg)
            _logger.error(error_msg)
            yield from self._stream_error_events(
                e, "I encountered an error processing your request. Please try again.", accumulated_text, metrics
            )
            return
        finally:
            # Also when the caller closes this generator early: llama-server stops generating.
            _close_stream(stream)

        # Convert tool call deltas to final format. Some local servers stream calls
        # without ids; give those a per-response id so results can be matched to them.
        for index, tool_call in tool_call_deltas.items():
            if not tool_call["id"]:
                tool_call["id"] = f"call_{index}"
        tool_calls = list(tool_call_deltas.values())
        resolved_finish_reason = finish_reason or "stop"

        # Update conversation history; calls of a reply that did not end in tool calls
        # (e.g. cut off at the token limit) do not run, so they are not stored.
        runs_tools = resolved_finish_reason in TOOL_CALL_FINISH_REASONS
        with self.conversation.reply_guard(generation) as current:
            if current:
                self._finalize_stream(accumulated_text, tool_calls if runs_tools else [])
        if not current:
            yield self._abandoned_final_event(metrics)
            return

        # Prepare tool calls for response
        ai_tool_calls = self._prepare_tool_calls_for_response(tool_calls)
        metrics.add_output_text(tool_call_argument_text(tool_calls))

        yield {
            "type": "final",
            "ai_message": accumulated_text,
            "ai_tool_calls": ai_tool_calls,
            "finish_reason": resolved_finish_reason,
            "metrics": dict(self._finish_response_metrics(metrics, resolved_finish_reason, len(ai_tool_calls))),
        }

    def _process_response(self, choice: Any) -> Any:
        """Process the API response and update conversation history."""
        from types import SimpleNamespace

        message = choice.message
        text_content = message.content or ""
        # A reply cut off at the token limit may hold partial tool calls; none run.
        cut_off = getattr(choice, "finish_reason", None) == "length"
        raw_tool_calls = [] if cut_off else (message.tool_calls or [])

        # Build tool calls list
        tool_calls: List[Dict[str, Any]] = []
        for index, tc in enumerate(raw_tool_calls):
            tool_calls.append(
                {
                    "id": tc.id or f"call_{index}",
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
            )

        # Add assistant message to history
        assistant_message: Dict[str, Any] = {"role": "assistant", "content": text_content}
        if tool_calls:
            assistant_message["tool_calls"] = tool_calls
        self.conversation.add_reply(assistant_message)

        # Return OpenAI-like response object
        finish_reason = "length" if cut_off else ("tool_calls" if tool_calls else "stop")
        return SimpleNamespace(
            message=SimpleNamespace(
                content=text_content,
                tool_calls=[
                    SimpleNamespace(
                        id=tc["id"],
                        function=SimpleNamespace(
                            name=tc["function"]["name"],
                            arguments=tc["function"]["arguments"],
                        ),
                    )
                    for tc in tool_calls
                ]
                if tool_calls
                else None,
            ),
            finish_reason=finish_reason,
        )

    def _finalize_stream(self, accumulated_text: str, tool_calls: List[Dict[str, Any]]) -> None:
        """Finalize the streaming response by updating messages."""
        # Create assistant message
        assistant_message: Dict[str, Any] = {"role": "assistant", "content": accumulated_text}
        if tool_calls:
            assistant_message["tool_calls"] = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": tc["function"],
                }
                for tc in tool_calls
            ]
        self.conversation.add_reply(assistant_message)

    def _prepare_tool_calls_for_response(self, tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Prepare tool calls for the final response."""
        result = []
        for tc in tool_calls:
            func = tc.get("function", {})
            func_name = func.get("name", "")
            func_args_raw = func.get("arguments", "{}")
            try:
                func_args = json.loads(func_args_raw) if func_args_raw else {}
            except json.JSONDecodeError:
                func_args = {}
            result.append(
                {
                    "id": tc.get("id"),
                    "function_name": func_name,
                    "arguments": func_args,
                }
            )
        return result
