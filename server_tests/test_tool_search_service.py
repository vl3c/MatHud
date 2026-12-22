"""
Tests for the Tool Search Service.

Tests semantic tool discovery, prompt construction, result parsing,
and edge case handling.
"""

from __future__ import annotations

import sys
import os
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest

# Setup path for imports - add static directory to path
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from server.tool_search_service import (
    API_SEARCH_FALLBACK_MODEL,
    MAX_SEARCH_RESULTS,
    TOOL_CATEGORIES,
    ToolSearchService,
    _TOOL_BY_NAME,
    _TOOL_NAME_INDEX,
    _search_cache,
    clear_search_cache,
)
from server.ai_model import AIModel
from server.functions_definitions import FUNCTIONS


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    """Clear the search cache before each test."""
    clear_search_cache()


class TestToolSearchServiceBasics:
    """Test basic ToolSearchService functionality."""

    def test_get_all_tools_returns_list(self) -> None:
        """get_all_tools should return a non-empty list."""
        tools = ToolSearchService.get_all_tools()
        assert isinstance(tools, list)
        assert len(tools) > 0

    def test_get_all_tools_matches_functions(self) -> None:
        """get_all_tools should return all FUNCTIONS."""
        tools = ToolSearchService.get_all_tools()
        assert len(tools) == len(FUNCTIONS)

    def test_build_tool_descriptions_format(self) -> None:
        """build_tool_descriptions should return properly formatted string."""
        descriptions = ToolSearchService.build_tool_descriptions()
        assert isinstance(descriptions, str)
        # Should have multiple lines (one per tool)
        lines = descriptions.strip().split("\n")
        assert len(lines) > 0
        # Each line should start with "- "
        for line in lines:
            assert line.startswith("- "), f"Line should start with '- ': {line}"

    def test_build_tool_descriptions_contains_tools(self) -> None:
        """build_tool_descriptions should contain known tool names."""
        descriptions = ToolSearchService.build_tool_descriptions()
        # Check for some known tools
        assert "create_point" in descriptions
        assert "create_circle" in descriptions
        assert "undo" in descriptions
        assert "redo" in descriptions

    def test_get_tool_by_name_found(self) -> None:
        """get_tool_by_name should return the tool when found."""
        tool = ToolSearchService.get_tool_by_name("create_point")
        assert tool is not None
        assert tool["function"]["name"] == "create_point"

    def test_get_tool_by_name_not_found(self) -> None:
        """get_tool_by_name should return None for unknown tools."""
        tool = ToolSearchService.get_tool_by_name("nonexistent_tool_xyz")
        assert tool is None

    def test_get_tool_by_name_all_tools(self) -> None:
        """get_tool_by_name should find all tools by their names."""
        for func in FUNCTIONS:
            name = func.get("function", {}).get("name")
            if name:
                tool = ToolSearchService.get_tool_by_name(name)
                assert tool is not None, f"Tool '{name}' should be found"


class TestToolNameParsing:
    """Test the _parse_tool_names static method."""

    def test_parse_simple_json_array(self) -> None:
        """Should parse a simple JSON array."""
        content = '["create_circle", "create_point"]'
        result = ToolSearchService._parse_tool_names(content)
        assert result == ["create_circle", "create_point"]

    def test_parse_json_with_whitespace(self) -> None:
        """Should handle JSON with extra whitespace."""
        content = '  ["create_circle",  "create_point"]  '
        result = ToolSearchService._parse_tool_names(content)
        assert result == ["create_circle", "create_point"]

    def test_parse_json_in_code_block(self) -> None:
        """Should extract JSON from markdown code blocks."""
        content = '```json\n["create_circle", "create_point"]\n```'
        result = ToolSearchService._parse_tool_names(content)
        assert result == ["create_circle", "create_point"]

    def test_parse_json_in_plain_code_block(self) -> None:
        """Should extract JSON from plain code blocks."""
        content = '```\n["create_circle", "create_point"]\n```'
        result = ToolSearchService._parse_tool_names(content)
        assert result == ["create_circle", "create_point"]

    def test_parse_json_with_surrounding_text(self) -> None:
        """Should extract JSON array from surrounding text."""
        content = 'Here are the tools: ["create_circle", "create_point"] that match.'
        result = ToolSearchService._parse_tool_names(content)
        assert result == ["create_circle", "create_point"]

    def test_parse_empty_array(self) -> None:
        """Should handle empty arrays."""
        content = "[]"
        result = ToolSearchService._parse_tool_names(content)
        assert result == []

    def test_parse_invalid_json(self) -> None:
        """Should return empty list for invalid JSON."""
        content = "not valid json at all"
        result = ToolSearchService._parse_tool_names(content)
        assert result == []

    def test_parse_filters_non_strings(self) -> None:
        """Should filter out non-string items."""
        content = '["create_circle", 123, "create_point", null]'
        result = ToolSearchService._parse_tool_names(content)
        assert result == ["create_circle", "create_point"]

    def test_parse_single_item(self) -> None:
        """Should handle single-item arrays."""
        content = '["create_circle"]'
        result = ToolSearchService._parse_tool_names(content)
        assert result == ["create_circle"]


class TestSearchToolsWithMock:
    """Test search_tools with mocked OpenAI client (API mode)."""

    @pytest.fixture(autouse=True)
    def _api_mode(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Force API search mode for these tests."""
        monkeypatch.setenv("TOOL_SEARCH_MODE", "api")

    @pytest.fixture
    def mock_client(self) -> MagicMock:
        """Create a mock OpenAI client."""
        client = MagicMock()
        return client

    @pytest.fixture
    def service(self, mock_client: MagicMock) -> ToolSearchService:
        """Create a ToolSearchService with mocked client."""
        return ToolSearchService(client=mock_client)

    def _setup_mock_response(self, mock_client: MagicMock, content: str) -> None:
        """Configure mock client to return specific content."""
        mock_message = MagicMock()
        mock_message.content = content
        mock_choice = MagicMock()
        mock_choice.message = mock_message
        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response

    def test_search_returns_tools(self, service: ToolSearchService, mock_client: MagicMock) -> None:
        """search_tools should return matching tool definitions."""
        self._setup_mock_response(mock_client, '["create_circle", "create_point"]')

        result = service.search_tools("draw a circle")

        assert len(result) == 2
        names = [t["function"]["name"] for t in result]
        assert "create_circle" in names
        assert "create_point" in names

    def test_search_respects_max_results(self, service: ToolSearchService, mock_client: MagicMock) -> None:
        """search_tools should limit results to max_results."""
        self._setup_mock_response(
            mock_client,
            '["create_circle", "create_point", "create_segment", "create_vector"]',
        )

        result = service.search_tools("draw shapes", max_results=2)

        assert len(result) == 2

    def test_search_empty_query_returns_empty(self, service: ToolSearchService, mock_client: MagicMock) -> None:
        """search_tools should return empty list for empty query."""
        result = service.search_tools("")
        assert result == []
        # Should not call the API
        mock_client.chat.completions.create.assert_not_called()

    def test_search_whitespace_query_returns_empty(self, service: ToolSearchService, mock_client: MagicMock) -> None:
        """search_tools should return empty list for whitespace-only query."""
        result = service.search_tools("   ")
        assert result == []
        mock_client.chat.completions.create.assert_not_called()

    def test_search_clamps_max_results_low(self, service: ToolSearchService, mock_client: MagicMock) -> None:
        """search_tools should clamp max_results to minimum of 1."""
        self._setup_mock_response(mock_client, '["create_circle"]')

        result = service.search_tools("draw", max_results=0)

        # Should still work with at least 1 result
        assert len(result) <= 1

    def test_search_clamps_max_results_high(self, service: ToolSearchService, mock_client: MagicMock) -> None:
        """search_tools should clamp max_results to MAX_SEARCH_RESULTS."""
        self._setup_mock_response(mock_client, '["create_circle", "create_point"]')

        # Passing 100 should be clamped to MAX_SEARCH_RESULTS
        service.search_tools("draw", max_results=100)

        call_args = mock_client.chat.completions.create.call_args
        messages = call_args.kwargs.get("messages", [])
        prompt = messages[0]["content"] if messages else ""
        assert f"up to {MAX_SEARCH_RESULTS} tool names" in prompt

    def test_search_filters_unknown_tools(self, service: ToolSearchService, mock_client: MagicMock) -> None:
        """search_tools should filter out unknown tool names from response."""
        self._setup_mock_response(
            mock_client,
            '["create_circle", "nonexistent_tool", "create_point"]',
        )

        result = service.search_tools("draw")

        # Only valid tools should be returned
        assert len(result) == 2
        names = [t["function"]["name"] for t in result]
        assert "nonexistent_tool" not in names

    def test_search_handles_api_error(self, service: ToolSearchService, mock_client: MagicMock) -> None:
        """search_tools should use fallback ranking on API error."""
        mock_client.chat.completions.create.side_effect = Exception("API Error")

        result = service.search_tools("draw a circle")

        assert len(result) > 0
        names = [t["function"]["name"] for t in result]
        assert "create_circle" in names

    def test_search_handles_empty_response(self, service: ToolSearchService, mock_client: MagicMock) -> None:
        """An empty API response falls back to keyword ranking, as an API error does."""
        self._setup_mock_response(mock_client, "")

        result = service.search_tools("draw a circle")

        names = [t["function"]["name"] for t in result]
        assert "create_circle" in names

    def test_search_handles_none_content(self, service: ToolSearchService, mock_client: MagicMock) -> None:
        """A reply with no content at all (None) also falls back to keyword ranking."""
        self._setup_mock_response(mock_client, "")
        mock_client.chat.completions.create.return_value.choices[0].message.content = None

        result = service.search_tools("draw a circle")

        names = [t["function"]["name"] for t in result]
        assert "create_circle" in names

    def test_search_uses_correct_model(self, service: ToolSearchService, mock_client: MagicMock) -> None:
        """search_tools should use the specified model."""
        self._setup_mock_response(mock_client, '["create_circle"]')
        model = AIModel.from_identifier("google/gemini-3.8-flash")

        service.search_tools("draw", model=model)

        call_args = mock_client.chat.completions.create.call_args
        assert call_args.kwargs.get("model") == "google/gemini-3.8-flash"

    def test_search_non_reasoning_model_request_shape(self, service: ToolSearchService, mock_client: MagicMock) -> None:
        """Non-reasoning Chat Completions models get temperature 0 and max_tokens."""
        self._setup_mock_response(mock_client, '["create_circle"]')
        model = AIModel.from_identifier("google/gemini-3.8-flash")

        service.search_tools("draw", model=model)

        call_args = mock_client.chat.completions.create.call_args
        assert call_args.kwargs.get("temperature") == 0.0
        assert call_args.kwargs.get("max_tokens") == 500
        assert "max_completion_tokens" not in call_args.kwargs
        assert "reasoning_effort" not in call_args.kwargs

    def test_search_openai_reasoning_model_request_shape(
        self, service: ToolSearchService, mock_client: MagicMock
    ) -> None:
        """OpenAI reasoning models on Chat Completions get reasoning_effort "none",
        max_completion_tokens and no temperature."""
        self._setup_mock_response(mock_client, '["create_circle"]')
        model = AIModel.from_identifier("gpt-6-sol")

        service.search_tools("draw", model=model)

        call_args = mock_client.chat.completions.create.call_args
        assert call_args.kwargs.get("model") == "gpt-6-sol"
        assert call_args.kwargs.get("reasoning_effort") == "none"
        assert call_args.kwargs.get("max_completion_tokens") == 500
        assert "max_tokens" not in call_args.kwargs
        assert "temperature" not in call_args.kwargs

    def test_search_replaces_astra_with_fallback_model(self, mock_client: MagicMock) -> None:
        """GPT-6 Astra rejects reasoning effort "none", so tool search uses the fallback model."""
        self._setup_mock_response(mock_client, '["create_circle"]')
        service = ToolSearchService(
            client=mock_client,
            default_model=AIModel.from_identifier("gpt-6-astra"),
        )

        service.search_tools("draw")

        call_args = mock_client.chat.completions.create.call_args
        assert call_args.kwargs.get("model") == API_SEARCH_FALLBACK_MODEL == "gpt-6-luna"
        assert call_args.kwargs.get("reasoning_effort") == "none"
        assert "temperature" not in call_args.kwargs

    def _own_client_service(self, mock_client: MagicMock, model_id: str) -> ToolSearchService:
        """A service with no client passed in; its lazily built OpenAI client is the mock."""
        service = ToolSearchService(default_model=AIModel.from_identifier(model_id))
        patch.object(ToolSearchService, "_initialize_api_key", return_value="test-key").start()
        patch("server.tool_search_service.OpenAI", return_value=mock_client).start()
        return service

    def test_search_own_client_replaces_non_openai_model(self, mock_client: MagicMock) -> None:
        """With no client passed in (e.g. the active provider is Anthropic), the service
        calls api.openai.com, so a non-OpenAI model is replaced by the fallback."""
        self._setup_mock_response(mock_client, '["create_circle"]')
        try:
            service = self._own_client_service(mock_client, "claude-sonnet-5")
            service.search_tools("draw")
        finally:
            patch.stopall()

        call_args = mock_client.chat.completions.create.call_args
        assert call_args.kwargs.get("model") == API_SEARCH_FALLBACK_MODEL

    def test_search_own_client_keeps_openai_model(self, mock_client: MagicMock) -> None:
        """An OpenAI model is kept when the service builds its own OpenAI client."""
        self._setup_mock_response(mock_client, '["create_circle"]')
        try:
            service = self._own_client_service(mock_client, "gpt-6-sol")
            service.search_tools("draw")
        finally:
            patch.stopall()

        call_args = mock_client.chat.completions.create.call_args
        assert call_args.kwargs.get("model") == "gpt-6-sol"

    def test_search_non_openai_reasoning_model_uses_max_tokens(
        self, service: ToolSearchService, mock_client: MagicMock
    ) -> None:
        """Non-OpenAI reasoning models should keep max_tokens."""
        self._setup_mock_response(mock_client, '["create_circle"]')
        model = AIModel(
            identifier="reasoning-openrouter-test",
            has_vision=False,
            is_reasoning_model=True,
            provider="openrouter",
        )

        service.search_tools("draw", model=model)

        call_args = mock_client.chat.completions.create.call_args
        assert call_args.kwargs.get("model") == "reasoning-openrouter-test"
        assert call_args.kwargs.get("max_tokens") == 500
        assert "max_completion_tokens" not in call_args.kwargs

    def _local_model(self) -> AIModel:
        return AIModel(identifier="qwen-local-test", has_vision=False, is_reasoning_model=False, provider="local_agent")

    def test_search_local_model_sends_the_reasoning_effort(
        self, service: ToolSearchService, mock_client: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """LocalAgent searches send the same reasoning effort as LocalAgent chat requests."""
        self._setup_mock_response(mock_client, '["create_circle"]')
        monkeypatch.setenv("MATHUD_LOCAL_REASONING_EFFORT", "low")

        service.search_tools("draw", model=self._local_model())

        call_args = mock_client.chat.completions.create.call_args
        assert call_args.kwargs.get("extra_body") == {"chat_template_kwargs": {"reasoning_effort": "low"}}
        assert call_args.kwargs.get("max_tokens") == 500

    def test_search_local_model_default_effort_sends_none(
        self, service: ToolSearchService, mock_client: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._setup_mock_response(mock_client, '["create_circle"]')
        monkeypatch.setenv("MATHUD_LOCAL_REASONING_EFFORT", "default")

        service.search_tools("draw", model=self._local_model())

        assert "extra_body" not in mock_client.chat.completions.create.call_args.kwargs

    def test_search_other_providers_send_no_template_kwargs(
        self, service: ToolSearchService, mock_client: MagicMock
    ) -> None:
        self._setup_mock_response(mock_client, '["create_circle"]')
        model = AIModel(identifier="openrouter-test", has_vision=False, is_reasoning_model=False, provider="openrouter")

        service.search_tools("draw", model=model)

        assert "extra_body" not in mock_client.chat.completions.create.call_args.kwargs

    def test_search_uses_reasoning_default_model_when_none(self, mock_client: MagicMock) -> None:
        """Default OpenAI reasoning model should be used as configured."""
        self._setup_mock_response(mock_client, '["create_circle"]')
        service = ToolSearchService(
            client=mock_client,
            default_model=AIModel.from_identifier("gpt-5.6-sol"),
        )

        service.search_tools("draw")

        call_args = mock_client.chat.completions.create.call_args
        assert call_args.kwargs.get("model") == "gpt-5.6-sol"
        assert call_args.kwargs.get("max_completion_tokens") == 500
        assert "max_tokens" not in call_args.kwargs

    def test_search_uses_default_model_when_none(self, service: ToolSearchService, mock_client: MagicMock) -> None:
        """search_tools should use the gpt-6-luna fallback when no model is specified."""
        self._setup_mock_response(mock_client, '["create_circle"]')

        service.search_tools("draw")

        call_args = mock_client.chat.completions.create.call_args
        assert call_args.kwargs.get("model") == "gpt-6-luna"
        assert call_args.kwargs.get("reasoning_effort") == "none"
        assert call_args.kwargs.get("max_completion_tokens") == 500
        assert "temperature" not in call_args.kwargs


class TestSearchToolsFormatted:
    """Test the search_tools_formatted method."""

    @pytest.fixture(autouse=True)
    def _api_mode(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Force API search mode for these tests."""
        monkeypatch.setenv("TOOL_SEARCH_MODE", "api")

    @pytest.fixture
    def mock_client(self) -> MagicMock:
        """Create a mock OpenAI client."""
        client = MagicMock()
        return client

    @pytest.fixture
    def service(self, mock_client: MagicMock) -> ToolSearchService:
        """Create a ToolSearchService with mocked client."""
        return ToolSearchService(client=mock_client)

    def _setup_mock_response(self, mock_client: MagicMock, content: str) -> None:
        """Configure mock client to return specific content."""
        mock_message = MagicMock()
        mock_message.content = content
        mock_choice = MagicMock()
        mock_choice.message = mock_message
        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response

    def test_formatted_returns_dict(self, service: ToolSearchService, mock_client: MagicMock) -> None:
        """search_tools_formatted should return a dict."""
        self._setup_mock_response(mock_client, '["create_circle"]')

        result = service.search_tools_formatted("draw")

        assert isinstance(result, dict)

    def test_formatted_contains_required_keys(self, service: ToolSearchService, mock_client: MagicMock) -> None:
        """search_tools_formatted result should have tools, count, and query."""
        self._setup_mock_response(mock_client, '["create_circle"]')

        result = service.search_tools_formatted("draw a circle")

        assert "tools" in result
        assert "count" in result
        assert "query" in result

    def test_formatted_count_matches_tools(self, service: ToolSearchService, mock_client: MagicMock) -> None:
        """count should match the number of tools returned."""
        self._setup_mock_response(mock_client, '["create_circle", "create_point"]')

        result = service.search_tools_formatted("draw shapes")

        assert result["count"] == len(result["tools"])
        assert result["count"] == 2

    def test_formatted_preserves_query(self, service: ToolSearchService, mock_client: MagicMock) -> None:
        """query field should contain the original query."""
        self._setup_mock_response(mock_client, '["create_circle"]')
        query = "draw a beautiful circle"

        result = service.search_tools_formatted(query)

        assert result["query"] == query

    def test_formatted_lists_tool_names(self, service: ToolSearchService, mock_client: MagicMock) -> None:
        """tools should name the found tools; their schemas reach the model through the tool list."""
        self._setup_mock_response(mock_client, '["create_circle", "create_point"]')

        result = service.search_tools_formatted("draw shapes")

        assert result["tools"] == ["create_circle", "create_point"]


class TestToolModeConfiguration:
    """Test tool mode configuration in OpenAIAPIBase."""

    def test_search_mode_tools_exist(self) -> None:
        """SEARCH_MODE_TOOLS should be defined and non-empty."""
        from server.conversation.tool_set import SEARCH_MODE_TOOLS

        assert isinstance(SEARCH_MODE_TOOLS, list)
        assert len(SEARCH_MODE_TOOLS) > 0

    def test_search_mode_contains_search_tools(self) -> None:
        """SEARCH_MODE_TOOLS should contain search_tools."""
        from server.conversation.tool_set import SEARCH_MODE_TOOLS

        names = [t.get("function", {}).get("name") for t in SEARCH_MODE_TOOLS]
        assert "search_tools" in names

    def test_search_mode_contains_essential_tools(self) -> None:
        """SEARCH_MODE_TOOLS should contain essential tools."""
        from server.conversation.tool_set import ESSENTIAL_TOOLS, SEARCH_MODE_TOOLS

        names = set(t.get("function", {}).get("name") for t in SEARCH_MODE_TOOLS)
        for essential in ESSENTIAL_TOOLS:
            assert essential in names, f"Essential tool '{essential}' missing"

    def test_search_mode_is_minimal(self) -> None:
        """SEARCH_MODE_TOOLS should be smaller than full FUNCTIONS."""
        from server.conversation.tool_set import SEARCH_MODE_TOOLS
        from server.functions_definitions import FUNCTIONS

        assert len(SEARCH_MODE_TOOLS) < len(FUNCTIONS)

    def test_essential_tools_defined(self) -> None:
        """ESSENTIAL_TOOLS should contain expected tools."""
        from server.conversation.tool_set import ESSENTIAL_TOOLS

        assert "undo" in ESSENTIAL_TOOLS
        assert "redo" in ESSENTIAL_TOOLS
        assert "get_current_canvas_state" in ESSENTIAL_TOOLS


class TestOpenAIAPIBaseToolModes:
    """Test OpenAIAPIBase tool mode methods."""

    def test_default_tool_mode_is_full(self) -> None:
        """Default tool mode should be 'full'."""
        with patch("server.openai_api_base.OpenAI"):
            from server.openai_api_base import OpenAIAPIBase

            with patch.object(OpenAIAPIBase, "_initialize_api_key", return_value="test-key"):
                api = OpenAIAPIBase()
                assert api.tool_set.mode == "full"

    def test_can_initialize_with_search_mode(self) -> None:
        """Should be able to initialize with search mode."""
        with patch("server.openai_api_base.OpenAI"):
            from server.conversation.tool_set import SEARCH_MODE_TOOLS
            from server.openai_api_base import OpenAIAPIBase

            with patch.object(OpenAIAPIBase, "_initialize_api_key", return_value="test-key"):
                api = OpenAIAPIBase(tool_mode="search")
                assert api.tool_set.mode == "search"
                assert len(api.tools) == len(SEARCH_MODE_TOOLS)

    def test_set_tool_mode_to_search(self) -> None:
        """set_tool_mode should switch to search mode."""
        with patch("server.openai_api_base.OpenAI"):
            from server.conversation.tool_set import SEARCH_MODE_TOOLS
            from server.openai_api_base import OpenAIAPIBase

            with patch.object(OpenAIAPIBase, "_initialize_api_key", return_value="test-key"):
                api = OpenAIAPIBase()
                api.set_tool_mode("search")
                assert api.tool_set.mode == "search"
                assert len(api.tools) == len(SEARCH_MODE_TOOLS)

    def test_set_tool_mode_to_full(self) -> None:
        """set_tool_mode should switch back to full mode."""
        with patch("server.openai_api_base.OpenAI"):
            from server.openai_api_base import OpenAIAPIBase
            from server.functions_definitions import FUNCTIONS

            with patch.object(OpenAIAPIBase, "_initialize_api_key", return_value="test-key"):
                api = OpenAIAPIBase(tool_mode="search")
                api.set_tool_mode("full")
                assert api.tool_set.mode == "full"
                assert len(api.tools) == len(FUNCTIONS)

    def test_set_tool_mode_invalid_raises(self) -> None:
        """set_tool_mode should raise for invalid mode."""
        with patch("server.openai_api_base.OpenAI"):
            from server.openai_api_base import OpenAIAPIBase

            with patch.object(OpenAIAPIBase, "_initialize_api_key", return_value="test-key"):
                api = OpenAIAPIBase()
                with pytest.raises(ValueError):
                    api.set_tool_mode("invalid")

    def test_custom_tools_override_mode(self) -> None:
        """Custom tools should override tool mode selection."""
        with patch("server.openai_api_base.OpenAI"):
            from server.openai_api_base import OpenAIAPIBase

            custom_tools = [{"type": "function", "function": {"name": "custom"}}]
            with patch.object(OpenAIAPIBase, "_initialize_api_key", return_value="test-key"):
                api = OpenAIAPIBase(tools=custom_tools, tool_mode="search")
                # Should use custom tools, not search mode tools
                assert len(api.tools) == 1
                assert api.tools[0]["function"]["name"] == "custom"


class TestSearchToolsFunctionDefinition:
    """Test that search_tools function is properly defined."""

    def test_search_tools_in_functions(self) -> None:
        """search_tools should be in FUNCTIONS list."""
        from server.functions_definitions import FUNCTIONS

        names = [f.get("function", {}).get("name") for f in FUNCTIONS]
        assert "search_tools" in names

    def test_search_tools_has_required_schema(self) -> None:
        """search_tools should have proper function schema."""
        tool = ToolSearchService.get_tool_by_name("search_tools")
        assert tool is not None

        func = tool["function"]
        assert func["name"] == "search_tools"
        assert "description" in func
        assert "parameters" in func

        params = func["parameters"]
        assert params["type"] == "object"
        assert "query" in params["properties"]
        assert "max_results" in params["properties"]
        assert "query" in params["required"]

    def test_numeric_integrate_has_required_schema(self) -> None:
        """numeric_integrate should expose method and step controls."""
        tool = ToolSearchService.get_tool_by_name("numeric_integrate")
        assert tool is not None

        func = tool["function"]
        assert func["name"] == "numeric_integrate"
        params = func["parameters"]
        assert params["type"] == "object"
        assert "expression" in params["properties"]
        assert "variable" in params["properties"]
        assert "lower_bound" in params["properties"]
        assert "upper_bound" in params["properties"]
        assert "method" in params["properties"]
        assert "steps" in params["properties"]

    def test_evaluate_expression_description_mentions_series_helpers(self) -> None:
        tool = ToolSearchService.get_tool_by_name("evaluate_expression")
        assert tool is not None
        description = tool["function"].get("description", "")
        assert "summation(" in description
        assert "product(" in description


class TestSearchToolsExclusion:
    """Test that search_tools is excluded from search results."""

    def test_search_tools_excluded_from_descriptions(self) -> None:
        """build_tool_descriptions should exclude search_tools by default."""
        descriptions = ToolSearchService.build_tool_descriptions()
        assert "- search_tools:" not in descriptions

    def test_search_tools_included_when_requested(self) -> None:
        """build_tool_descriptions can include search_tools if requested."""
        descriptions = ToolSearchService.build_tool_descriptions(exclude_meta_tools=False)
        assert "- search_tools:" in descriptions

    def test_search_filters_out_search_tools(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """search_tools should not appear in search results (API mode)."""
        monkeypatch.setenv("TOOL_SEARCH_MODE", "api")
        mock_client = MagicMock()
        mock_message = MagicMock()
        mock_message.content = '["search_tools", "create_circle", "create_point"]'
        mock_choice = MagicMock()
        mock_choice.message = mock_message
        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response

        service = ToolSearchService(client=mock_client)
        result = service.search_tools("find tools")

        names = [t["function"]["name"] for t in result]
        assert "search_tools" not in names
        assert "create_circle" in names
        assert "create_point" in names


class TestObjectFormatParsing:
    """Test parsing of object format responses like {"tools": [...]}."""

    def test_parse_object_with_tools_key(self) -> None:
        """Should parse object with 'tools' key."""
        content = '{"tools": ["create_circle", "create_point"]}'
        result = ToolSearchService._parse_tool_names(content)
        assert result == ["create_circle", "create_point"]

    def test_parse_object_in_code_block(self) -> None:
        """Should extract object from code block."""
        content = '```json\n{"tools": ["create_circle"]}\n```'
        result = ToolSearchService._parse_tool_names(content)
        assert result == ["create_circle"]

    def test_parse_object_with_surrounding_text(self) -> None:
        """Should extract object from surrounding text."""
        content = 'Here are the tools: {"tools": ["create_circle", "undo"]} end.'
        result = ToolSearchService._parse_tool_names(content)
        assert result == ["create_circle", "undo"]

    def test_parse_object_without_tools_key(self) -> None:
        """Object without 'tools' key falls back to array extraction."""
        # The parser will find the embedded array as a fallback
        content = '{"result": ["create_circle"]}'
        result = ToolSearchService._parse_tool_names(content)
        # Falls back to extracting the array inside
        assert result == ["create_circle"]

    def test_parse_object_with_no_arrays(self) -> None:
        """Should return empty for object with no extractable arrays."""
        content = '{"message": "no tools found"}'
        result = ToolSearchService._parse_tool_names(content)
        assert result == []

    def test_parse_prefers_direct_array(self) -> None:
        """Should still work with direct array format."""
        content = '["create_circle", "undo"]'
        result = ToolSearchService._parse_tool_names(content)
        assert result == ["create_circle", "undo"]


class TestDynamicToolInjection:
    """Test inject_tools and reset_tools methods."""

    def test_inject_tools_replaces_tool_set(self) -> None:
        """A first inject_tools should replace the default tool set."""
        with patch("server.openai_api_base.OpenAI"):
            from server.openai_api_base import OpenAIAPIBase

            with patch.object(OpenAIAPIBase, "_initialize_api_key", return_value="test-key"):
                api = OpenAIAPIBase()
                original_count = len(api.tools)

                # Inject just 2 tools
                custom_tools = [
                    {"type": "function", "function": {"name": "create_circle"}},
                    {"type": "function", "function": {"name": "create_point"}},
                ]
                api.tool_set.load(custom_tools, include_essentials=False)

                assert len(api.tools) == 2
                assert len(api.tools) < original_count

    def test_inject_tools_includes_essentials_by_default(self) -> None:
        """inject_tools should include essential tools by default."""
        with patch("server.openai_api_base.OpenAI"):
            from server.conversation.tool_set import ESSENTIAL_TOOLS
            from server.openai_api_base import OpenAIAPIBase

            with patch.object(OpenAIAPIBase, "_initialize_api_key", return_value="test-key"):
                api = OpenAIAPIBase()

                custom_tools = [
                    {"type": "function", "function": {"name": "create_circle"}},
                ]
                api.tool_set.load(custom_tools, include_essentials=True)

                names = {t.get("function", {}).get("name") for t in api.tools}
                assert "create_circle" in names
                for essential in ESSENTIAL_TOOLS:
                    assert essential in names

    def test_inject_tools_no_duplicate_essentials(self) -> None:
        """inject_tools should not duplicate essentials if already present."""
        with patch("server.openai_api_base.OpenAI"):
            from server.openai_api_base import OpenAIAPIBase

            with patch.object(OpenAIAPIBase, "_initialize_api_key", return_value="test-key"):
                api = OpenAIAPIBase()

                # Include undo in the injected tools
                custom_tools = [
                    {"type": "function", "function": {"name": "create_circle"}},
                    {"type": "function", "function": {"name": "undo"}},
                ]
                api.tool_set.load(custom_tools, include_essentials=True)

                names = [t.get("function", {}).get("name") for t in api.tools]
                # undo should appear only once
                assert names.count("undo") == 1

    def test_reset_tools_restores_full_mode(self) -> None:
        """reset_tools should restore tools based on current mode."""
        with patch("server.openai_api_base.OpenAI"):
            from server.openai_api_base import OpenAIAPIBase
            from server.functions_definitions import FUNCTIONS

            with patch.object(OpenAIAPIBase, "_initialize_api_key", return_value="test-key"):
                api = OpenAIAPIBase(tool_mode="full")

                # Inject minimal tools
                api.tool_set.load([{"type": "function", "function": {"name": "test"}}], include_essentials=False)
                assert len(api.tools) == 1

                # Reset
                api.tool_set.unload()
                assert len(api.tools) == len(FUNCTIONS)

    def test_reset_tools_restores_search_mode(self) -> None:
        """reset_tools should restore search mode tools if in search mode."""
        with patch("server.openai_api_base.OpenAI"):
            from server.conversation.tool_set import SEARCH_MODE_TOOLS
            from server.openai_api_base import OpenAIAPIBase

            with patch.object(OpenAIAPIBase, "_initialize_api_key", return_value="test-key"):
                api = OpenAIAPIBase(tool_mode="search")

                # Inject different tools
                api.tool_set.load([{"type": "function", "function": {"name": "test"}}], include_essentials=False)

                # Reset
                api.tool_set.unload()
                assert len(api.tools) == len(SEARCH_MODE_TOOLS)

    @staticmethod
    def _search_mode_api() -> Any:
        with patch("server.openai_api_base.OpenAI"):
            from server.openai_api_base import OpenAIAPIBase

            with patch.object(OpenAIAPIBase, "_initialize_api_key", return_value="test-key"):
                return OpenAIAPIBase(tool_mode="search")

    @staticmethod
    def _tool(name: str) -> Dict[str, Any]:
        return {"type": "function", "function": {"name": name}}

    def test_injected_tools_accumulate_after_the_essentials(self) -> None:
        """Later searches add tools after those already loaded, which keep their place."""
        from server.conversation.tool_set import SEARCH_MODE_TOOLS

        api = self._search_mode_api()
        api.tool_set.load([self._tool("create_circle"), self._tool("create_point")])
        api.tool_set.load([self._tool("create_point"), self._tool("draw_function")])

        names = [t["function"]["name"] for t in api.tools]
        essentials = [t["function"]["name"] for t in SEARCH_MODE_TOOLS]
        assert names == essentials + ["create_circle", "create_point", "draw_function"]
        assert api.tool_set.loaded_names() == ["create_circle", "create_point", "draw_function"]

    def test_injecting_known_tools_leaves_the_tool_list_unchanged(self) -> None:
        """Re-finding loaded tools must not reorder the list (it leads every prompt)."""
        api = self._search_mode_api()
        api.tool_set.load([self._tool("create_circle"), self._tool("create_point")])
        before = [t["function"]["name"] for t in api.tools]
        api.tool_set.load([self._tool("create_point"), self._tool("create_circle")])
        assert [t["function"]["name"] for t in api.tools] == before

    def test_loaded_tools_past_the_limit_keep_only_the_latest_search(self) -> None:
        """Past MAX_LOADED_TOOLS only the latest search's tools stay loaded."""
        from server.conversation.tool_set import MAX_LOADED_TOOLS

        api = self._search_mode_api()
        api.tool_set.load([self._tool(f"tool_{i}") for i in range(MAX_LOADED_TOOLS)])
        api.tool_set.load([self._tool("tool_3"), self._tool("tool_new")])

        assert api.tool_set.loaded_names() == ["tool_3", "tool_new"]

    def test_changing_tool_mode_unloads_searched_tools(self) -> None:
        """Switching tool mode starts from that mode's default tools."""
        from server.functions_definitions import FUNCTIONS

        api = self._search_mode_api()
        api.tool_set.load([self._tool("create_circle")])
        api.set_tool_mode("full")
        assert not api.tool_set.has_loaded
        assert api.tool_set.loaded_names() == []
        assert len(api.tools) == len(FUNCTIONS)


class TestExtractListFromParsed:
    """Test the _extract_list_from_parsed helper method."""

    def test_extract_from_list(self) -> None:
        """Should extract strings from a list."""
        result = ToolSearchService._extract_list_from_parsed(["a", "b", "c"])
        assert result == ["a", "b", "c"]

    def test_extract_from_dict_with_tools(self) -> None:
        """Should extract from dict with 'tools' key."""
        result = ToolSearchService._extract_list_from_parsed({"tools": ["a", "b"]})
        assert result == ["a", "b"]

    def test_extract_filters_non_strings(self) -> None:
        """Should filter out non-string items."""
        result = ToolSearchService._extract_list_from_parsed(["a", 1, "b", None])
        assert result == ["a", "b"]

    def test_extract_from_empty_list(self) -> None:
        """Should return empty for empty list."""
        result = ToolSearchService._extract_list_from_parsed([])
        assert result == []

    def test_extract_from_dict_without_tools(self) -> None:
        """Should return empty for dict without 'tools' key."""
        result = ToolSearchService._extract_list_from_parsed({"other": ["a"]})
        assert result == []

    def test_extract_from_string(self) -> None:
        """Should return empty for non-list/dict types."""
        result = ToolSearchService._extract_list_from_parsed("not a list")
        assert result == []

    def test_extract_from_none(self) -> None:
        """Should return empty for None."""
        result = ToolSearchService._extract_list_from_parsed(None)
        assert result == []


class TestLocalSearch:
    """Test the local search engine."""

    @pytest.fixture(autouse=True)
    def _setup(self) -> None:
        clear_search_cache()
        self.service = ToolSearchService.__new__(ToolSearchService)
        self.service._client = None
        self.service._client_initialized = False
        self.service.default_model = None
        self.service.last_error = None

    def test_local_search_returns_results(self) -> None:
        """search_tools_local should return matching tools."""
        results = self.service.search_tools_local("draw a circle")
        assert len(results) > 0
        names = [t["function"]["name"] for t in results]
        assert "create_circle" in names

    def test_local_search_respects_max_results(self) -> None:
        """search_tools_local should limit results."""
        results = self.service.search_tools_local("create something", max_results=3)
        assert len(results) <= 3

    def test_local_search_drops_weak_matches(self) -> None:
        """Matches far below the best score are left out instead of filling max_results."""
        results = self.service.search_tools_local("save workspace as a named scene", max_results=20)
        names = [t["function"]["name"] for t in results]
        assert names[0] == "save_workspace"
        assert "construct_midpoint" not in names

    def test_local_search_empty_query(self) -> None:
        """search_tools_local should return empty for empty tokens."""
        results = self.service.search_tools_local("")
        assert results == []

    def test_local_search_excludes_search_tools(self) -> None:
        """search_tools_local should not return search_tools."""
        results = self.service.search_tools_local("search for tools", max_results=20)
        names = [t["function"]["name"] for t in results]
        assert "search_tools" not in names

    def test_local_search_finds_solve(self) -> None:
        """Local search should find solve for equation queries."""
        results = self.service.search_tools_local("solve x^2 = 4")
        names = [t["function"]["name"] for t in results[:3]]
        assert "solve" in names

    def test_local_search_finds_workspace(self) -> None:
        """Local search should find workspace tools."""
        results = self.service.search_tools_local("save workspace as test")
        names = [t["function"]["name"] for t in results[:3]]
        assert "save_workspace" in names

    def test_local_search_finds_parametric(self) -> None:
        """Local search should find parametric functions."""
        results = self.service.search_tools_local("draw parametric curve x=cos(t) y=sin(t)")
        names = [t["function"]["name"] for t in results[:3]]
        assert "draw_parametric_function" in names

    def test_local_search_graph_vs_function(self) -> None:
        """'graph f(x)' should match draw_function, not generate_graph."""
        results = self.service.search_tools_local("graph f(x) = sin(x)")
        names = [t["function"]["name"] for t in results[:3]]
        assert "draw_function" in names

    def test_local_search_graph_theory(self) -> None:
        """Graph with vertices/edges should match graph theory tools."""
        results = self.service.search_tools_local("create a directed graph with vertices A B C and edges A-B B-C")
        names = [t["function"]["name"] for t in results[:3]]
        assert "generate_graph" in names

    def test_local_search_deterministic(self) -> None:
        """Same query should always return same results."""
        r1 = self.service.search_tools_local("draw a triangle")
        clear_search_cache()
        r2 = self.service.search_tools_local("draw a triangle")
        n1 = [t["function"]["name"] for t in r1]
        n2 = [t["function"]["name"] for t in r2]
        assert n1 == n2


class TestSearchCache:
    """Test the LRU result cache."""

    @pytest.fixture(autouse=True)
    def _setup(self, monkeypatch: pytest.MonkeyPatch) -> None:
        clear_search_cache()
        monkeypatch.setenv("TOOL_SEARCH_MODE", "local")

    def test_cache_returns_same_results(self) -> None:
        """Cached results should match original results."""
        service = ToolSearchService.__new__(ToolSearchService)
        service._client = None
        service._client_initialized = False
        service.default_model = None
        service.last_error = None

        r1 = service.search_tools("draw a circle")
        r2 = service.search_tools("draw a circle")
        n1 = [t["function"]["name"] for t in r1]
        n2 = [t["function"]["name"] for t in r2]
        assert n1 == n2

    def test_cache_populated_after_search(self) -> None:
        """Cache should have an entry after a search."""
        service = ToolSearchService.__new__(ToolSearchService)
        service._client = None
        service._client_initialized = False
        service.default_model = None
        service.last_error = None

        assert len(_search_cache) == 0
        service.search_tools("draw a circle")
        assert len(_search_cache) == 1

    def test_clear_cache(self) -> None:
        """clear_search_cache should empty the cache."""
        service = ToolSearchService.__new__(ToolSearchService)
        service._client = None
        service._client_initialized = False
        service.default_model = None
        service.last_error = None

        service.search_tools("draw")
        assert len(_search_cache) > 0
        clear_search_cache()
        assert len(_search_cache) == 0

    def test_different_queries_different_cache_keys(self) -> None:
        """Different queries should use different cache keys."""
        service = ToolSearchService.__new__(ToolSearchService)
        service._client = None
        service._client_initialized = False
        service.default_model = None
        service.last_error = None

        service.search_tools("draw a circle")
        service.search_tools("solve equation")
        assert len(_search_cache) == 2


class TestSearchModeSwitching:
    """Test TOOL_SEARCH_MODE env var switching."""

    @pytest.fixture(autouse=True)
    def _setup(self) -> None:
        clear_search_cache()

    def test_local_mode_no_api_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Local mode should not call the API."""
        monkeypatch.setenv("TOOL_SEARCH_MODE", "local")
        mock_client = MagicMock()
        service = ToolSearchService(client=mock_client)

        results = service.search_tools("draw a circle")

        mock_client.chat.completions.create.assert_not_called()
        assert len(results) > 0
        names = [t["function"]["name"] for t in results]
        assert "create_circle" in names

    def test_api_mode_calls_api(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """API mode should call the OpenAI API."""
        monkeypatch.setenv("TOOL_SEARCH_MODE", "api")
        mock_client = MagicMock()
        mock_message = MagicMock()
        mock_message.content = '["create_circle"]'
        mock_choice = MagicMock()
        mock_choice.message = mock_message
        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response

        service = ToolSearchService(client=mock_client)
        results = service.search_tools("draw a circle")

        mock_client.chat.completions.create.assert_called_once()
        assert len(results) == 1

    def test_default_mode_is_hybrid(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Default mode (no env var) should be hybrid."""
        monkeypatch.delenv("TOOL_SEARCH_MODE", raising=False)
        mock_client = MagicMock()
        service = ToolSearchService(client=mock_client)

        # Hybrid uses local first; high-confidence queries won't hit the API
        results = service.search_tools("draw a circle")

        mock_client.chat.completions.create.assert_not_called()
        assert len(results) > 0

    def test_hybrid_mode_uses_local_when_confident(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Hybrid mode should use local results when confidence is high."""
        monkeypatch.setenv("TOOL_SEARCH_MODE", "hybrid")
        mock_client = MagicMock()
        service = ToolSearchService(client=mock_client)

        # "draw a circle" should have high confidence locally
        results = service.search_tools("create a circle at 0,0 with radius 5")

        # Should not need API for a confident local match
        mock_client.chat.completions.create.assert_not_called()
        names = [t["function"]["name"] for t in results]
        assert "create_circle" in names


class TestToolCategoryRegistry:
    """Test the TOOL_CATEGORIES constant and indices."""

    def test_categories_not_empty(self) -> None:
        """TOOL_CATEGORIES should be non-empty."""
        assert len(TOOL_CATEGORIES) > 0

    def test_all_category_tools_exist(self) -> None:
        """Every tool listed in a category should exist in FUNCTIONS."""
        all_tool_names = {f.get("function", {}).get("name") for f in FUNCTIONS}
        for cat_name, entry in TOOL_CATEGORIES.items():
            for tool_name in entry["tools"]:
                assert tool_name in all_tool_names, (
                    f"Tool '{tool_name}' in category '{cat_name}' not found in FUNCTIONS"
                )

    def test_name_index_populated(self) -> None:
        """Tool name index should be populated."""
        assert len(_TOOL_NAME_INDEX) > 0
        # "create" should index multiple tools
        assert len(_TOOL_NAME_INDEX.get("create", [])) > 5

    def test_tool_by_name_lookup(self) -> None:
        """_TOOL_BY_NAME should include all tools."""
        assert "create_circle" in _TOOL_BY_NAME
        assert "search_tools" in _TOOL_BY_NAME  # meta-tools still in lookup
        assert "undo" in _TOOL_BY_NAME


class TestLazyClientInitialization:
    """Test that OpenAI client is lazily initialized."""

    def test_no_client_needed_for_local_mode(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Local mode should work without API key."""
        monkeypatch.setenv("TOOL_SEARCH_MODE", "local")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        service = ToolSearchService.__new__(ToolSearchService)
        service._client = None
        service._client_initialized = False
        service.default_model = None
        service.last_error = None

        results = service.search_tools("draw a circle")
        assert len(results) > 0
