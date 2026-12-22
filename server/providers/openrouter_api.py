"""
MatHud OpenRouter API Provider

OpenRouter API implementation as a self-contained provider module.
Uses OpenAI SDK with custom base_url for OpenRouter's OpenAI-compatible API.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import Optional

import httpx2
from openai import OpenAI

from server.ai_model import AIModel
from server.conversation.tool_set import ToolMode
from server.env_config import get_api_key
from server.functions_definitions import FunctionDefinition
from server.openai_completions_api import OpenAIChatCompletionsAPI
from server.providers import PROVIDER_OPENROUTER, ProviderRegistry


_logger = logging.getLogger("mathud")

# Overrides OpenRouterAPI.MAX_RETRIES; the scenario harness pins it to 0 so every
# request it counts against its request cap is one request sent.
MAX_RETRIES_ENV = "MATHUD_OPENROUTER_MAX_RETRIES"


def configured_max_retries(default: int) -> int:
    """SDK retries from MATHUD_OPENROUTER_MAX_RETRIES (a non-negative integer), else ``default``."""
    raw = os.getenv(MAX_RETRIES_ENV, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value < 0:
        _logger.warning("Invalid %s value %r; using %d", MAX_RETRIES_ENV, raw, default)
        return default
    return value


def _get_openrouter_api_key() -> str:
    """Get the OpenRouter API key from environment."""
    # required=True (default): OpenRouter is an explicitly opted-in provider,
    # so a missing key is a configuration error rather than a graceful fallback.
    return get_api_key("OPENROUTER_API_KEY")


class OpenRouterAPI(OpenAIChatCompletionsAPI):
    """OpenRouter API provider.

    Uses OpenAI SDK with OpenRouter's OpenAI-compatible endpoint.
    Inherits all streaming and completion logic from OpenAIChatCompletionsAPI.
    """

    LOG_NAME = "OpenRouter API"

    # OpenRouter base URL
    OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

    # OpenRouter returns reasoning as reasoning_details, which must be sent back
    # unchanged after a tool call (Gemini 3 thought signatures).
    PRESERVE_REASONING_DETAILS = True

    # OpenRouter emits keepalive bytes while the upstream model is still
    # processing, so the read timeout only trips when the connection goes
    # truly silent (a stalled provider), not while a model is thinking.
    # With one retry the worst case is ~2x60s + backoff (~125s), which must
    # stay below the client's REASONING_TIMEOUT_MS (300s) so a stall surfaces
    # as a proper error event instead of a blind UI timeout.
    REQUEST_TIMEOUT = httpx2.Timeout(connect=10.0, read=60.0, write=10.0, pool=10.0)
    MAX_RETRIES = 1

    def __init__(
        self,
        model: Optional[AIModel] = None,
        temperature: float = 0.2,
        tools: Optional[Sequence[FunctionDefinition]] = None,
        max_tokens: int = 16000,
        tool_mode: ToolMode = "full",
    ) -> None:
        """Initialize OpenRouter API client.

        Args:
            model: AI model to use. Defaults to Gemini 3.8 Flash.
            temperature: Sampling temperature.
            tools: Custom tool definitions.
            max_tokens: Maximum tokens in response.
            tool_mode: Tool mode - "full" or "search".
        """
        super().__init__(model, temperature, tools, max_tokens, tool_mode)

    def _create_client(self) -> OpenAI:
        """The OpenAI client with OpenRouter's base URL."""
        return OpenAI(
            api_key=_get_openrouter_api_key(),
            base_url=self.OPENROUTER_BASE_URL,
            timeout=self.REQUEST_TIMEOUT,
            max_retries=configured_max_retries(self.MAX_RETRIES),
            default_headers={
                "HTTP-Referer": "https://mathud.app",
                "X-Title": "MatHud",
            },
        )

    def _default_model(self) -> AIModel:
        return AIModel.from_identifier("google/gemini-3.8-flash")

    def _system_role(self) -> str:
        """Role of the system prompt: "developer" for OpenAI models, "system" for the rest,
        since not every upstream provider understands the developer role."""
        return "developer" if self.model.id.startswith("openai/") else "system"

    def set_model(self, identifier: str) -> None:
        """Set the model and match the system prompt role to it."""
        super().set_model(identifier)
        system_message = self.conversation.leading_system_message()
        if system_message is not None:
            system_message["role"] = self._system_role()


# Self-register with provider registry
ProviderRegistry.register(PROVIDER_OPENROUTER, OpenRouterAPI)
