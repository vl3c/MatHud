"""
Finds the tools that fit a description of a task.

The search mode is selected by the ``TOOL_SEARCH_MODE`` environment variable:

* ``local``  -- keyword + category index, no API call
* ``api``   -- a model picks the tools from their descriptions
* ``hybrid`` (default) -- local first, fall back to API when confidence is low
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

from openai import OpenAI

from server.ai_model import PROVIDER_OPENAI, AIModel
from server.env_config import get_api_key
from server.functions_definitions import FunctionDefinition
from server.tool_search.api_search import build_search_request, fallback_tool_names
from server.tool_search.local_search import search_locally
from server.tool_search.result_cache import cache_results, cached_results
from server.tool_search.tool_index import EXCLUDED_FROM_SEARCH, TOOL_BY_NAME
from server.tool_search.tool_name_parser import parse_tool_names

_logger = logging.getLogger("mathud")

# Model for API tool search when no model is given, and in place of models that
# cannot run it: the search request sends reasoning_effort "none", which
# GPT-6 Astra rejects.
API_SEARCH_FALLBACK_MODEL = "gpt-6-luna"
_MODELS_REJECTING_NO_REASONING = frozenset({"gpt-6-astra"})

# A local search in hybrid mode asks the model when its best score is below this.
CONFIDENCE_THRESHOLD = 6.0

# Every loaded tool's schema is sent with each later request, so a search returns at
# most MAX_SEARCH_RESULTS tools.
DEFAULT_SEARCH_RESULTS = 5
MAX_SEARCH_RESULTS = 6


def configured_search_mode() -> str:
    """The ``TOOL_SEARCH_MODE`` the service uses: ``local``, ``api`` or ``hybrid`` (the default).

    Any other value searches locally, as ``search_tools`` treats it.
    """
    mode = os.getenv("TOOL_SEARCH_MODE", "hybrid").strip().lower()
    return mode if mode in ("api", "hybrid") else "local"


class ToolSearchService:
    """Service for tool discovery via local keyword matching or AI-powered search."""

    def __init__(
        self,
        client: Optional[OpenAI] = None,
        default_model: Optional[AIModel] = None,
    ) -> None:
        """Initialize the tool search service.

        Args:
            client: Optional OpenAI-compatible client. If not provided, creates
                one only when API mode is actually needed.
            default_model: Optional default model to use for API-based search.
        """
        self._client = client
        self._client_initialized = client is not None
        # Without a supplied client the service builds its own for api.openai.com.
        self._client_supplied = client is not None
        self.default_model = default_model
        self.last_error: Optional[str] = None
        self._last_local_top_score: float = 0.0

    @property
    def client(self) -> OpenAI:
        """Lazily initialize the OpenAI client on first access."""
        if not self._client_initialized:
            self._client = OpenAI(api_key=get_api_key("OPENAI_API_KEY"))
            self._client_initialized = True
        assert self._client is not None
        return self._client

    @client.setter
    def client(self, value: OpenAI) -> None:
        self._client = value
        self._client_initialized = True
        self._client_supplied = True

    def search_tools(
        self,
        query: str,
        model: Optional[AIModel] = None,
        max_results: int = DEFAULT_SEARCH_RESULTS,
    ) -> List[FunctionDefinition]:
        """Search for tools matching a query description.

        Dispatches to local or API search based on ``TOOL_SEARCH_MODE`` env var.

        Args:
            query: Description of what the user wants to accomplish.
            model: AI model to use for matching (API mode only).
            max_results: Maximum number of tools to return (1 to MAX_SEARCH_RESULTS).

        Returns:
            List of matching tool definitions, ordered by relevance.
        """
        if not query or not query.strip():
            _logger.warning("Tool search called with empty query")
            return []
        self.last_error = None

        max_results = max(1, min(MAX_SEARCH_RESULTS, max_results))

        mode = configured_search_mode()

        cache_key = f"{mode}:{query.lower().strip()}:{max_results}"
        cached = cached_results(cache_key)
        if cached is not None:
            return cached

        if mode == "api":
            results = self._search_tools_api(query, model, max_results)
        elif mode == "hybrid":
            results = self.search_tools_local(query, max_results)
            if not results or self._last_local_top_score < CONFIDENCE_THRESHOLD:
                results = self._search_tools_api(query, model, max_results)
        else:  # "local" (default)
            results = self.search_tools_local(query, max_results)

        cache_results(cache_key, results)
        return results

    def search_tools_formatted(
        self,
        query: str,
        model: Optional[AIModel] = None,
        max_results: int = DEFAULT_SEARCH_RESULTS,
    ) -> Dict[str, Any]:
        """Search for tools and return formatted result for AI consumption.

        The result names the tools rather than repeating their schemas: the server
        loads the found tools into the request's tool list, which already carries
        each schema, while this result stays in the conversation history.

        Args:
            query: Description of what the user wants to accomplish.
            model: AI model to use for matching.
            max_results: Maximum number of tools to return.

        Returns:
            Dict with the found tool names under 'tools', plus 'count' and 'query'.
        """
        tools = self.search_tools(query, model, max_results)
        return {
            "tools": [tool["function"]["name"] for tool in tools],
            "count": len(tools),
            "query": query,
        }

    def search_tools_local(self, query: str, max_results: int = 10) -> List[FunctionDefinition]:
        """The tools that match the query's words best, by score. No API call is made."""
        matches = search_locally(query, max_results)
        self._last_local_top_score = matches.top_score
        _logger.info(f"Local tool search for '{query}' found {len(matches.tools)} tools")
        return matches.tools

    def _search_tools_api(
        self, query: str, model: Optional[AIModel] = None, max_results: int = 10
    ) -> List[FunctionDefinition]:
        """The tools a model picks for the query; the tools that share its words when it picks none or fails.

        Args:
            query: Description of what the user wants to accomplish.
            model: AI model to use for matching. Defaults to the instance
                default model, then to API_SEARCH_FALLBACK_MODEL.
            max_results: Maximum number of tools to return.

        Returns:
            List of matching tool definitions, ordered by relevance.
        """
        model = self._resolve_search_model(model)
        try:
            names = self._ask_model_for_tools(query, model, max_results)
        except Exception as e:
            self.last_error = str(e)
            _logger.error(f"Tool search failed: {e}")
            names = []
        tools = [
            TOOL_BY_NAME[name]
            for name in names or fallback_tool_names(query, max_results)
            if name in TOOL_BY_NAME and name not in EXCLUDED_FROM_SEARCH
        ][:max_results]
        _logger.info(f"Tool search for '{query}' found {len(tools)} tools")
        return tools

    def _ask_model_for_tools(self, query: str, model: AIModel, max_results: int) -> List[str]:
        """The tool names a model answers with."""
        response = self.client.chat.completions.create(**build_search_request(model, query, max_results))
        content = response.choices[0].message.content
        if not content:
            _logger.warning("Tool search returned empty response")
            return []
        return parse_tool_names(content)

    def _resolve_search_model(self, model: Optional[AIModel]) -> AIModel:
        """Pick the model for an API search: the given one, else the instance
        default, else the fallback. The fallback also replaces any model that
        rejects reasoning effort "none", and any non-OpenAI model when the
        service built its own OpenAI client (the active provider, e.g.
        Anthropic, had no OpenAI-compatible client to pass in)."""
        if model is None:
            model = self.default_model
        if model is None or model.id in _MODELS_REJECTING_NO_REASONING:
            return AIModel.from_identifier(API_SEARCH_FALLBACK_MODEL)
        if not self._client_supplied and model.provider != PROVIDER_OPENAI:
            return AIModel.from_identifier(API_SEARCH_FALLBACK_MODEL)
        return model
