from __future__ import annotations

import json
import os
import tempfile
import unittest
from typing import Any, Dict, List, Optional
from unittest.mock import Mock, patch

from server.app_manager import AppManager, MatHudFlask
from server.workspace_manager import WorkspaceManager
from server.openai_completions_api import OpenAIChatCompletionsAPI
from server.openai_responses_api import OpenAIResponsesAPI
from server.tool_search.service import DEFAULT_SEARCH_RESULTS


class TestRoutes(unittest.TestCase):
    def setUp(self) -> None:
        """Set up test client before each test."""
        # Set test environment variables to disable authentication
        self.original_require_auth: Optional[str] = os.environ.get("REQUIRE_AUTH")
        os.environ["REQUIRE_AUTH"] = "false"

        self.app: MatHudFlask = AppManager.create_app()
        self.client = self.app.test_client()
        self.app.config["TESTING"] = True

    def tearDown(self) -> None:
        """Clean up after each test."""
        # Restore original REQUIRE_AUTH environment variable
        if self.original_require_auth is not None:
            os.environ["REQUIRE_AUTH"] = self.original_require_auth
        else:
            os.environ.pop("REQUIRE_AUTH", None)

    def test_index_route(self) -> None:
        """Test the index route returns HTML."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.content_type)

    def _use_temp_workspaces_dir(self) -> str:
        """Point the app at a throwaway workspaces dir so tests leave no files behind."""
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.app.workspace_manager = WorkspaceManager(temp_dir.name)
        return temp_dir.name

    def test_automation_settings_report_search_mode_and_retries(self) -> None:
        env = {"TOOL_SEARCH_MODE": "hybrid", "MATHUD_OPENROUTER_MAX_RETRIES": ""}
        with patch.dict(os.environ, env):
            data = self.client.get("/api/automation_settings").get_json()["data"]
        self.assertEqual(data["tool_search_mode"], "hybrid")
        self.assertEqual(data["openrouter_max_retries"], 1)  # OpenRouterAPI.MAX_RETRIES
        with patch.dict(os.environ, {"TOOL_SEARCH_MODE": " LOCAL ", "MATHUD_OPENROUTER_MAX_RETRIES": "0"}):
            data = self.client.get("/api/automation_settings").get_json()["data"]
        self.assertEqual((data["tool_search_mode"], data["openrouter_max_retries"]), ("local", 0))
        with patch.dict(os.environ, {"TOOL_SEARCH_MODE": "bogus"}):
            data = self.client.get("/api/automation_settings").get_json()["data"]
        self.assertEqual(data["tool_search_mode"], "local")  # unknown modes search locally

    def test_workspace_operations(self) -> None:
        """Test workspace CRUD operations."""
        self._use_temp_workspaces_dir()
        # Test creating a workspace
        test_state = {"test": "data"}
        response = self.client.post("/save_workspace", json={"state": test_state, "name": "test_workspace"})
        data = json.loads(response.data)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["status"], "success")

        # Test listing workspaces
        response = self.client.get("/list_workspaces")
        data = json.loads(response.data)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["status"], "success")
        self.assertIn("test_workspace", data["data"])

        # Test loading workspace
        response = self.client.get("/load_workspace?name=test_workspace")
        data = json.loads(response.data)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["data"]["state"], test_state)

        # Test deleting workspace
        response = self.client.post("/delete_workspace", json={"name": "test_workspace"})
        data = json.loads(response.data)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["status"], "success")

        # Verify workspace is deleted
        response = self.client.get("/list_workspaces")
        data = json.loads(response.data)
        self.assertNotIn("test_workspace", data["data"])

    def test_delete_workspace_rejects_cross_site_simple_requests(self) -> None:
        """Deletes need POST + JSON; GET links and form/text posts cannot trigger them."""
        workspaces_dir = self._use_temp_workspaces_dir()
        response = self.client.post("/save_workspace", json={"state": {"test": "data"}, "name": "keep_me"})
        self.assertEqual(response.status_code, 200)

        response = self.client.get("/delete_workspace?name=keep_me")
        self.assertEqual(response.status_code, 405)

        response = self.client.post("/delete_workspace", data={"name": "keep_me"})
        self.assertEqual(response.status_code, 415)

        response = self.client.post("/delete_workspace", data='{"name": "keep_me"}', content_type="text/plain")
        self.assertEqual(response.status_code, 415)

        self.assertTrue(os.path.exists(os.path.join(workspaces_dir, "keep_me.json")))

    def test_workspace_name_with_a_space_is_refused_with_the_rule(self) -> None:
        self._use_temp_workspaces_dir()
        for response in (
            self.client.post("/save_workspace", json={"state": {"test": "data"}, "name": "My Project"}),
            self.client.post("/delete_workspace", json={"name": "My Project"}),
        ):
            self.assertEqual(response.status_code, 400)
            self.assertIn("letters, digits, underscores and hyphens", response.get_json()["message"])
        response = self.client.get("/load_workspace?name=My%20Project")
        self.assertIn("letters, digits, underscores and hyphens", response.get_json()["message"])

    @patch("server.openai_completions_api.OpenAIChatCompletionsAPI.create_chat_completion")
    def test_send_message(self, mock_chat: Mock) -> None:
        """Test the send_message route."""

        # Configure mock response
        class MockMessage:
            content = "Test response"
            tool_calls = None

        class MockResponse:
            message = MockMessage()
            finish_reason = "stop"

        mock_chat.return_value = MockResponse()

        # Pin a model that routes to the mocked Chat Completions call; the default model uses
        # the Responses API, which this test does not mock (it would reach the real provider).
        prompt = {"user_message": "test message", "use_vision": False, "ai_model": "chat-completions-test-model"}
        test_message = {"message": json.dumps(prompt), "svg_state": None}
        response = self.client.post("/send_message", json=test_message)
        data = json.loads(response.data)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["status"], "success")
        self.assertIn("ai_message", data["data"])
        self.assertIn("ai_tool_calls", data["data"])

    def test_new_conversation_route(self) -> None:
        """Test the new_conversation route resets the AI conversation history."""
        # Simulate existing conversation history in both APIs (standard + reasoning).
        self.app.ai_api.messages.append({"role": "user", "content": "test message"})
        self.app.ai_api.messages.append({"role": "assistant", "content": "Test response"})
        self.app.responses_api.messages.append({"role": "user", "content": "test message"})
        self.app.responses_api.messages.append({"role": "assistant", "content": "Test response"})

        # Check that the conversation history has more than the initial developer message
        self.assertGreater(len(self.app.ai_api.messages), 1)
        self.assertGreater(len(self.app.responses_api.messages), 1)

        # Now, call the new_conversation route
        response = self.client.post("/new_conversation")
        data = json.loads(response.data)

        # Check that the response is successful
        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["message"], "New conversation started.")

        # Check that the conversation history has been reset
        self.assertEqual(len(self.app.ai_api.messages), 1)
        self.assertEqual(self.app.ai_api.messages[0]["role"], "developer")
        self.assertEqual(len(self.app.responses_api.messages), 1)
        self.assertEqual(self.app.responses_api.messages[0]["role"], "developer")

    def test_debug_canvas_state_comparison_returns_metrics(self) -> None:
        payload = {
            "canvas_state": {
                "Points": [
                    {"name": "B", "args": {"position": {"x": 1, "y": 2}}},
                    {"name": "A", "args": {"position": {"x": 0, "y": 0}}},
                ],
                "Segments": [
                    {
                        "name": "s1",
                        "args": {"p1": "A", "p2": "B", "label": {"text": "", "visible": False}},
                        "_p1_coords": [0, 0],
                        "_p2_coords": [1, 2],
                    }
                ],
            }
        }

        response = self.client.post("/api/debug/canvas-state-comparison", json=payload)
        data = json.loads(response.data)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["status"], "success")
        self.assertIn("metrics", data["data"])
        self.assertIn("summary", data["data"])
        self.assertIn("full", data["data"])

        summary_segments = data["data"]["summary"]["Segments"]
        self.assertEqual(summary_segments[0]["name"], "s1")
        self.assertNotIn("_p1_coords", summary_segments[0])

    def test_debug_canvas_state_comparison_is_disabled_when_deployed(self) -> None:
        with (
            patch("server.app_manager.AppManager.requires_auth", return_value=False),
            patch("server.app_manager.AppManager.is_deployed", return_value=True),
        ):
            response = self.client.post(
                "/api/debug/canvas-state-comparison",
                json={"canvas_state": {"Points": []}},
            )

        data = json.loads(response.data)
        self.assertEqual(response.status_code, 404)
        self.assertEqual(data["status"], "error")

    def test_error_handling(self) -> None:
        """Test error handling in routes."""
        # Test invalid workspace name
        response = self.client.get("/load_workspace?name=nonexistent")
        data = json.loads(response.data)
        self.assertEqual(response.status_code, 404)
        self.assertEqual(data["status"], "error")

        # Test missing workspace name
        response = self.client.post("/delete_workspace", json={})
        data = json.loads(response.data)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(data["status"], "error")

        # Test missing message
        response = self.client.post("/send_message", json={"invalid": "format"})
        data = json.loads(response.data)
        self.assertEqual(response.status_code, 400)  # Changed from 500 to 400 for invalid request
        self.assertEqual(data["status"], "error")
        self.assertIn("message", data["message"].lower())  # Error message should mention 'message'


class TestAPIRouting(unittest.TestCase):
    """Test API routing between Chat Completions and Responses APIs."""

    def setUp(self) -> None:
        """Set up test client before each test."""
        self.original_require_auth: Optional[str] = os.environ.get("REQUIRE_AUTH")
        os.environ["REQUIRE_AUTH"] = "false"

        self.app: MatHudFlask = AppManager.create_app()
        self.client = self.app.test_client()
        self.app.config["TESTING"] = True

    def tearDown(self) -> None:
        """Clean up after each test."""
        if self.original_require_auth is not None:
            os.environ["REQUIRE_AUTH"] = self.original_require_auth
        else:
            os.environ.pop("REQUIRE_AUTH", None)

    def test_app_has_both_apis(self) -> None:
        """Test that app manager initializes both API instances."""
        self.assertIsNotNone(self.app.ai_api)
        self.assertIsNotNone(self.app.responses_api)
        self.assertIsInstance(self.app.ai_api, OpenAIChatCompletionsAPI)
        self.assertIsInstance(self.app.responses_api, OpenAIResponsesAPI)

    def test_app_apis_default_to_search_tool_mode(self) -> None:
        """App should start in search-first tool mode for reduced initial payload."""
        self.assertEqual(self.app.ai_api.tool_set.mode, "search")
        self.assertEqual(self.app.responses_api.tool_set.mode, "search")

    def test_standard_model_uses_completions_api(self) -> None:
        """Test that standard models route to Chat Completions API."""
        # Every OpenAI model is a reasoning model; an ID missing from MODEL_CONFIGS
        # stands in for a standard OpenAI model on the Chat Completions API.
        self.app.ai_api.set_model("chat-completions-test-model")

        # Check model is not a reasoning model
        model = self.app.ai_api.get_model()
        self.assertFalse(model.is_reasoning_model)

    def test_reasoning_model_identified(self) -> None:
        """Test that reasoning models are correctly identified."""
        # Set a reasoning model
        self.app.ai_api.set_model("gpt-6-sol")
        self.app.responses_api.set_model("gpt-6-sol")

        # Check both APIs have the model set
        self.assertEqual(self.app.ai_api.get_model().id, "gpt-6-sol")
        self.assertEqual(self.app.responses_api.get_model().id, "gpt-6-sol")
        self.assertTrue(self.app.ai_api.get_model().is_reasoning_model)

    @patch.object(OpenAIChatCompletionsAPI, "create_chat_completion_stream")
    def test_stream_route_uses_completions_for_standard_model(self, mock_stream: Mock) -> None:
        """Test /send_message_stream uses Chat Completions for standard models."""
        # Configure mock to return an iterator
        mock_stream.return_value = iter(
            [
                {"type": "token", "text": "Hello"},
                {"type": "final", "ai_message": "Hello", "ai_tool_calls": [], "finish_reason": "stop"},
            ]
        )

        test_message = {
            "message": json.dumps(
                {
                    "user_message": "test",
                    "use_vision": False,
                    "ai_model": "chat-completions-test-model",  # Not in MODEL_CONFIGS: standard model
                }
            ),
            "svg_state": None,
        }

        self.client.post("/send_message_stream", json=test_message)

        # Check that Chat Completions API was called (not Responses API)
        mock_stream.assert_called_once()

    @patch.object(OpenAIResponsesAPI, "create_response_stream")
    @patch.object(OpenAIChatCompletionsAPI, "set_model")
    def test_stream_route_uses_responses_for_reasoning_model(self, mock_set_model: Mock, mock_stream: Mock) -> None:
        """Test /send_message_stream uses Responses API for reasoning models."""
        # Configure mock to return an iterator
        mock_stream.return_value = iter(
            [
                {"type": "reasoning", "text": "Thinking..."},
                {"type": "token", "text": "Answer"},
                {"type": "final", "ai_message": "Answer", "ai_tool_calls": [], "finish_reason": "stop"},
            ]
        )

        # Pre-set the model to a reasoning model
        self.app.ai_api.model = self.app.ai_api.model.from_identifier("gpt-6-sol")

        test_message = {
            "message": json.dumps(
                {
                    "user_message": "test",
                    "use_vision": False,
                    "ai_model": "gpt-6-sol",  # Reasoning model
                }
            ),
            "svg_state": None,
        }

        self.client.post("/send_message_stream", json=test_message)

        # Check that Responses API was called
        mock_stream.assert_called_once()

    def test_model_selector_options(self) -> None:
        """Test that all expected models are configured."""
        from server.ai_model import AIModel

        # Every OpenAI model uses the Responses API; OpenRouter models use Chat Completions.
        reasoning_models = ["gpt-6-sol", "gpt-6-astra", "gpt-6-luna", "gpt-5.6-sol"]
        standard_models = ["google/gemini-3.8-flash", "anthropic/claude-opus-5.5", "qwen/qwen3.8-27b:free"]

        for model_id in reasoning_models:
            model = AIModel.from_identifier(model_id)
            self.assertTrue(model.is_reasoning_model, f"{model_id} should be reasoning")

        for model_id in standard_models:
            model = AIModel.from_identifier(model_id)
            self.assertFalse(model.is_reasoning_model, f"{model_id} should not be reasoning")


class TestStreamingResponseFormat(unittest.TestCase):
    """Test streaming response format for both APIs."""

    def setUp(self) -> None:
        """Set up test client before each test."""
        self.original_require_auth: Optional[str] = os.environ.get("REQUIRE_AUTH")
        os.environ["REQUIRE_AUTH"] = "false"

        self.app: MatHudFlask = AppManager.create_app()
        self.client = self.app.test_client()
        self.app.config["TESTING"] = True

    def tearDown(self) -> None:
        """Clean up after each test."""
        if self.original_require_auth is not None:
            os.environ["REQUIRE_AUTH"] = self.original_require_auth
        else:
            os.environ.pop("REQUIRE_AUTH", None)

    @patch.object(OpenAIChatCompletionsAPI, "create_chat_completion_stream")
    def test_stream_response_ndjson_format(self, mock_stream: Mock) -> None:
        """Test streaming response is in NDJSON format."""
        mock_stream.return_value = iter(
            [
                {"type": "token", "text": "Hello"},
                {"type": "final", "ai_message": "Hello", "ai_tool_calls": [], "finish_reason": "stop"},
            ]
        )

        test_message = {
            "message": json.dumps(
                {"user_message": "test", "use_vision": False, "ai_model": "chat-completions-test-model"}
            ),
            "svg_state": None,
        }

        response = self.client.post("/send_message_stream", json=test_message)

        # Check content type
        self.assertEqual(response.content_type, "application/x-ndjson")

        # Parse NDJSON response
        lines = response.data.decode("utf-8").strip().split("\n")
        events = [json.loads(line) for line in lines if line.strip()]

        # Should have token and final events
        self.assertGreater(len(events), 0)

        # Last event should be final
        self.assertEqual(events[-1]["type"], "final")
        self.assertIn("ai_message", events[-1])
        self.assertIn("ai_tool_calls", events[-1])
        self.assertIn("finish_reason", events[-1])

    @patch.object(OpenAIResponsesAPI, "create_response_stream")
    @patch.object(OpenAIChatCompletionsAPI, "set_model")
    def test_reasoning_stream_includes_reasoning_events(self, mock_set_model: Mock, mock_stream: Mock) -> None:
        """Test reasoning model stream includes reasoning events."""
        mock_stream.return_value = iter(
            [
                {"type": "reasoning", "text": "Let me think..."},
                {"type": "token", "text": "The answer is"},
                {"type": "final", "ai_message": "The answer is", "ai_tool_calls": [], "finish_reason": "stop"},
            ]
        )

        # Pre-set the model to a reasoning model
        self.app.ai_api.model = self.app.ai_api.model.from_identifier("gpt-6-sol")

        test_message = {
            "message": json.dumps({"user_message": "test", "use_vision": False, "ai_model": "gpt-6-sol"}),
            "svg_state": None,
        }

        response = self.client.post("/send_message_stream", json=test_message)

        # Parse NDJSON response
        lines = response.data.decode("utf-8").strip().split("\n")
        events = [json.loads(line) for line in lines if line.strip()]

        # Should have reasoning event
        reasoning_events = [e for e in events if e.get("type") == "reasoning"]
        self.assertGreater(len(reasoning_events), 0)
        self.assertEqual(reasoning_events[0]["text"], "Let me think...")


class TestInterceptSearchTools(unittest.TestCase):
    """Test the _intercept_search_tools function for filtering tool calls."""

    def setUp(self) -> None:
        """Set up test client before each test."""
        self.original_require_auth: Optional[str] = os.environ.get("REQUIRE_AUTH")
        os.environ["REQUIRE_AUTH"] = "false"

        self.app: MatHudFlask = AppManager.create_app()
        self.app.config["TESTING"] = True

    def tearDown(self) -> None:
        """Clean up after each test."""
        if self.original_require_auth is not None:
            os.environ["REQUIRE_AUTH"] = self.original_require_auth
        else:
            os.environ.pop("REQUIRE_AUTH", None)

    def test_no_search_tools_returns_unchanged(self) -> None:
        """When no search_tools call, tool_calls should be returned unchanged."""
        from server.tool_loading import _intercept_search_tools

        tool_calls = [
            {"function_name": "create_circle", "arguments": {"x": 0, "y": 0}},
            {"function_name": "create_point", "arguments": {"x": 10, "y": 20}},
        ]

        result = _intercept_search_tools(self.app, tool_calls)

        self.assertEqual(result, tool_calls)
        self.assertEqual(len(result), 2)

    def test_empty_tool_calls_returns_empty(self) -> None:
        """Empty tool_calls should return empty list."""
        from server.tool_loading import _intercept_search_tools

        result = _intercept_search_tools(self.app, [])

        self.assertEqual(result, [])

    @patch("server.tool_search.service.ToolSearchService")
    def test_filters_disallowed_tools(self, mock_service_class: Mock) -> None:
        """Tools not in search results should be filtered out."""
        from server.tool_loading import _intercept_search_tools

        # Mock search_tools to return only create_circle
        mock_service = Mock()
        mock_service.search_tools.return_value = [
            {"function": {"name": "create_circle"}},
        ]
        mock_service_class.return_value = mock_service

        tool_calls = [
            {"function_name": "search_tools", "arguments": {"query": "draw circle"}},
            {"function_name": "create_circle", "arguments": {"x": 0, "y": 0}},
            {"function_name": "delete_all", "arguments": {}},  # Not in search results
        ]

        result = _intercept_search_tools(self.app, tool_calls)

        # search_tools and create_circle should be allowed (essentials include search_tools)
        # delete_all should be filtered out
        names = [c.get("function_name") for c in result]
        self.assertIn("search_tools", names)
        self.assertIn("create_circle", names)
        self.assertNotIn("delete_all", names)

    @patch("server.tool_search.service.ToolSearchService")
    def test_essential_tools_always_allowed(self, mock_service_class: Mock) -> None:
        """Essential tools should always be allowed even if not in search results."""
        from server.tool_loading import _intercept_search_tools

        # Mock search_tools to return only create_circle (no essentials)
        mock_service = Mock()
        mock_service.search_tools.return_value = [
            {"function": {"name": "create_circle"}},
        ]
        mock_service_class.return_value = mock_service

        tool_calls = [
            {"function_name": "search_tools", "arguments": {"query": "draw"}},
            {"function_name": "undo", "arguments": {}},  # Essential tool
            {"function_name": "create_circle", "arguments": {}},
        ]

        result = _intercept_search_tools(self.app, tool_calls)

        names = [c.get("function_name") for c in result]
        self.assertIn("undo", names)  # Essential should be allowed
        self.assertIn("create_circle", names)

    @patch("server.tool_search.service.ToolSearchService")
    def test_every_search_call_loads_its_tools(self, mock_service_class: Mock) -> None:
        """Each search_tools call of a reply runs, and the tools of all of them are loaded."""
        from server.tool_loading import _intercept_search_tools

        found = {
            "draw a graph": [{"function": {"name": "generate_graph"}}],
            "shortest path": [{"function": {"name": "analyze_graph"}}],
        }
        mock_service = Mock()
        mock_service.search_tools.side_effect = lambda query, max_results: found[query]
        mock_service_class.return_value = mock_service

        tool_calls = [
            {"function_name": "search_tools", "arguments": {"query": "draw a graph"}},
            {"function_name": "search_tools", "arguments": {"query": "shortest path"}},
            {"function_name": "analyze_graph", "arguments": {}},
        ]

        result = _intercept_search_tools(self.app, tool_calls)

        self.assertEqual(mock_service.search_tools.call_count, 2)
        self.assertEqual(self.app.ai_api.tool_set.loaded_names(), ["generate_graph", "analyze_graph"])
        self.assertIn("analyze_graph", [c.get("function_name") for c in result])

    @patch("server.tool_search.service.ToolSearchService")
    def test_tools_loaded_by_an_earlier_search_stay_allowed(self, mock_service_class: Mock) -> None:
        """A call to a tool an earlier search loaded is kept next to a new search."""
        from server.tool_loading import _intercept_search_tools

        self.app.ai_api.tool_set.load([{"function": {"name": "create_point"}}])
        mock_service = Mock()
        mock_service.search_tools.return_value = [{"function": {"name": "create_circle"}}]
        mock_service_class.return_value = mock_service

        tool_calls = [
            {"function_name": "search_tools", "arguments": {"query": "draw circle"}},
            {"function_name": "create_point", "arguments": {}},
        ]

        result = _intercept_search_tools(self.app, tool_calls)

        self.assertIn("create_point", [c.get("function_name") for c in result])

    @patch("server.tool_search.service.ToolSearchService")
    def test_found_tools_that_do_not_fit_are_not_allowed(self, mock_service_class: Mock) -> None:
        """A reply's searches finding more tools than can be loaded keep only the loaded ones callable."""
        from server.conversation.tool_set import MAX_LOADED_TOOLS
        from server.tool_loading import _intercept_search_tools

        found = [{"function": {"name": f"tool_{i}"}} for i in range(MAX_LOADED_TOOLS + 2)]
        mock_service = Mock()
        mock_service.search_tools.return_value = found
        mock_service_class.return_value = mock_service

        tool_calls = [
            {"function_name": "search_tools", "arguments": {"query": "everything"}},
            {"function_name": "tool_0", "arguments": {}},
            {"function_name": f"tool_{MAX_LOADED_TOOLS + 1}", "arguments": {}},
        ]

        names = [c.get("function_name") for c in _intercept_search_tools(self.app, tool_calls)]

        self.assertIn("tool_0", names)
        self.assertNotIn(f"tool_{MAX_LOADED_TOOLS + 1}", names)

    def test_empty_query_returns_unchanged(self) -> None:
        """search_tools with empty query should return tool_calls unchanged."""
        from server.tool_loading import _intercept_search_tools

        tool_calls = [
            {"function_name": "search_tools", "arguments": {"query": ""}},
            {"function_name": "create_circle", "arguments": {}},
        ]

        result = _intercept_search_tools(self.app, tool_calls)

        # Should return unchanged because query is empty
        self.assertEqual(result, tool_calls)

    @patch("server.tool_search.service.ToolSearchService")
    def test_service_error_returns_unchanged(self, mock_service_class: Mock) -> None:
        """On ToolSearchService error, original tool_calls should be returned."""
        from server.tool_loading import _intercept_search_tools

        mock_service = Mock()
        mock_service.search_tools.side_effect = Exception("API Error")
        mock_service_class.return_value = mock_service

        tool_calls = [
            {"function_name": "search_tools", "arguments": {"query": "draw"}},
            {"function_name": "create_circle", "arguments": {}},
            {"function_name": "delete_all", "arguments": {}},
        ]

        result = _intercept_search_tools(self.app, tool_calls)

        # On error, should return original calls unchanged
        self.assertEqual(result, tool_calls)

    @patch("server.tool_search.service.ToolSearchService")
    def test_handles_json_string_arguments(self, mock_service_class: Mock) -> None:
        """Should handle arguments as JSON string (from some API responses)."""
        from server.tool_loading import _intercept_search_tools

        mock_service = Mock()
        mock_service.search_tools.return_value = [
            {"function": {"name": "create_point"}},
        ]
        mock_service_class.return_value = mock_service

        tool_calls: list[dict[str, Any]] = [
            {
                "function_name": "search_tools",
                "arguments": '{"query": "point", "max_results": 5}',  # JSON string
            },
            {"function_name": "create_point", "arguments": {}},
        ]

        result = _intercept_search_tools(self.app, tool_calls)

        names = [c.get("function_name") for c in result]
        self.assertIn("search_tools", names)
        self.assertIn("create_point", names)

    @patch("server.tool_search.service.ToolSearchService")
    def test_handles_alternative_function_key(self, mock_service_class: Mock) -> None:
        """Should handle tool calls with 'function' key instead of 'function_name'."""
        from server.tool_loading import _intercept_search_tools

        mock_service = Mock()
        mock_service.search_tools.return_value = [
            {"function": {"name": "create_circle"}},
        ]
        mock_service_class.return_value = mock_service

        # Some API responses use 'function' key with nested 'name'
        tool_calls: List[Dict[str, Any]] = [
            {"function": {"name": "search_tools"}, "arguments": {"query": "circle"}},
            {"function": {"name": "create_circle"}, "arguments": {}},
            {"function": {"name": "delete_all"}, "arguments": {}},
        ]

        result = _intercept_search_tools(self.app, tool_calls)

        # Extract names using the same logic as the function
        names = [c.get("function_name") or c.get("function", {}).get("name") for c in result]
        self.assertIn("search_tools", names)
        self.assertIn("create_circle", names)
        self.assertNotIn("delete_all", names)

    @patch("server.tool_search.service.ToolSearchService")
    def test_injects_tools_into_both_apis(self, mock_service_class: Mock) -> None:
        """Should inject tools into both ai_api and responses_api."""
        from server.tool_loading import _intercept_search_tools

        mock_service = Mock()
        returned_tools = [{"function": {"name": "create_circle"}}]
        mock_service.search_tools.return_value = returned_tools
        mock_service_class.return_value = mock_service

        # Spy on ToolSet.load
        with (
            patch.object(self.app.ai_api.tool_set, "load") as mock_ai_inject,
            patch.object(self.app.responses_api.tool_set, "load") as mock_resp_inject,
        ):
            tool_calls = [
                {"function_name": "search_tools", "arguments": {"query": "circle"}},
            ]

            _intercept_search_tools(self.app, tool_calls)

            mock_ai_inject.assert_called_once_with(returned_tools, include_essentials=True)
            mock_resp_inject.assert_called_once_with(returned_tools, include_essentials=True)

    @patch("server.tool_search.service.ToolSearchService")
    def test_injects_tools_into_active_provider_when_distinct(self, mock_service_class: Mock) -> None:
        """Should inject into the active non-OpenAI provider as well."""
        from server.tool_loading import _intercept_search_tools

        mock_service = Mock()
        returned_tools = [{"function": {"name": "create_circle"}}]
        mock_service.search_tools.return_value = returned_tools
        mock_service_class.return_value = mock_service

        provider = Mock()
        provider.client = Mock()
        provider.get_model.return_value = self.app.ai_api.get_model()
        provider.tool_set.loaded_names.return_value = []

        with (
            patch.object(self.app.ai_api.tool_set, "load") as mock_ai_inject,
            patch.object(self.app.responses_api.tool_set, "load") as mock_resp_inject,
        ):
            tool_calls = [
                {"function_name": "search_tools", "arguments": {"query": "circle"}},
            ]

            _intercept_search_tools(self.app, tool_calls, provider=provider)

            mock_ai_inject.assert_called_once_with(returned_tools, include_essentials=True)
            mock_resp_inject.assert_called_once_with(returned_tools, include_essentials=True)
            provider.tool_set.load.assert_called_once_with(returned_tools, include_essentials=True)


class TestSearchToolHelpers(unittest.TestCase):
    """Helper-level tests for search tool interception/injection parsing."""

    def test_extract_search_query_and_limit_handles_json_args(self) -> None:
        from server.tool_loading import _extract_search_query_and_limit

        call = {"function_name": "search_tools", "arguments": '{"query":"area","max_results":3}'}
        query, limit = _extract_search_query_and_limit(call)
        self.assertEqual(query, "area")
        self.assertEqual(limit, 3)

    def test_extract_search_query_and_limit_defaults_on_invalid(self) -> None:
        from server.tool_loading import _extract_search_query_and_limit

        call = {"function_name": "search_tools", "arguments": "not-json"}
        query, limit = _extract_search_query_and_limit(call)
        self.assertEqual(query, "")
        self.assertEqual(limit, DEFAULT_SEARCH_RESULTS)

    def test_extract_injectable_tools_ignores_tool_definitions(self) -> None:
        """Only the app's own definitions load: a result carrying definitions loads nothing."""
        from server.tool_loading import _extract_injectable_tools

        payload = json.dumps(
            {
                "tool_call_1": {
                    "query": "circle",
                    "tools": [{"function": {"name": "create_circle"}}],
                }
            }
        )
        self.assertIsNone(_extract_injectable_tools(payload))

    def test_extract_injectable_tools_resolves_tool_names(self) -> None:
        from server.functions_definitions import FUNCTIONS
        from server.tool_loading import _extract_injectable_tools

        payload = json.dumps({"tool_call_1": {"query": "circle", "tools": ["create_circle", "no_such_tool"]}})
        tools = _extract_injectable_tools(payload)
        expected = next(tool for tool in FUNCTIONS if tool["function"]["name"] == "create_circle")
        self.assertEqual(tools, [expected])

    def test_extract_injectable_tools_merges_every_search_result(self) -> None:
        from server.tool_loading import _extract_injectable_tools

        payload = json.dumps(
            {
                "tool_call_1": {"query": "graph", "tools": ["generate_graph", "create_point"]},
                "tool_call_2": {"query": "path", "tools": ["analyze_graph", "create_point"]},
            }
        )
        tools = _extract_injectable_tools(payload)
        assert tools is not None
        self.assertEqual(
            [tool["function"]["name"] for tool in tools], ["generate_graph", "create_point", "analyze_graph"]
        )

    def test_extract_injectable_tools_ignores_non_search_payload(self) -> None:
        from server.tool_loading import _extract_injectable_tools

        payload = json.dumps({"tool_call_1": {"value": 123}})
        tools = _extract_injectable_tools(payload)
        self.assertIsNone(tools)


if __name__ == "__main__":
    unittest.main()
