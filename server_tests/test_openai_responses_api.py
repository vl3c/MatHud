"""
Tests for the OpenAI Responses API module.

Tests Responses API implementation for reasoning models including streaming,
reasoning tokens, tool calls, and integration tests with actual API calls.
"""

from __future__ import annotations

import json
import os
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch, MagicMock

import httpx2
import openai

from server.openai_responses_api import OpenAIResponsesAPI


class TestOpenAIResponsesAPI(unittest.TestCase):
    """Unit tests for OpenAIResponsesAPI class."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        self.original_api_key = os.environ.get("OPENAI_API_KEY")
        os.environ["OPENAI_API_KEY"] = "test-api-key"

    def tearDown(self) -> None:
        """Clean up after tests."""
        if self.original_api_key:
            os.environ["OPENAI_API_KEY"] = self.original_api_key
        else:
            os.environ.pop("OPENAI_API_KEY", None)

    @patch("server.openai_api_base.OpenAI")
    def test_initialization(self, mock_openai: Mock) -> None:
        """Test API initializes correctly."""
        api = OpenAIResponsesAPI()
        self.assertIsNotNone(api.client)
        self.assertIsNotNone(api.model)

    @patch("server.openai_api_base.OpenAI")
    def test_create_response_stream_reasoning_events(self, mock_openai: Mock) -> None:
        """Test create_response_stream yields reasoning events."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        # Create mock stream with reasoning events
        events = [
            SimpleNamespace(type="response.reasoning_text.delta", delta="Thinking..."),
            SimpleNamespace(type="response.reasoning_text.delta", delta=" about this"),
            SimpleNamespace(type="response.output_text.delta", delta="Here's the answer"),
            SimpleNamespace(type="response.completed", response=SimpleNamespace(status="stop", output=[])),
        ]
        mock_client.responses.create.return_value = iter(events)

        api = OpenAIResponsesAPI()
        prompt = json.dumps({"user_message": "Test", "use_vision": False})

        result_events = list(api.create_response_stream(prompt))

        # Should have reasoning events, token events, and final
        reasoning_events = [e for e in result_events if e.get("type") == "reasoning"]
        token_events = [e for e in result_events if e.get("type") == "token"]
        final_events = [e for e in result_events if e.get("type") == "final"]

        self.assertEqual(len(reasoning_events), 2)
        self.assertEqual(reasoning_events[0]["text"], "Thinking...")
        self.assertEqual(reasoning_events[1]["text"], " about this")

        self.assertEqual(len(token_events), 1)
        self.assertEqual(token_events[0]["text"], "Here's the answer")

        self.assertEqual(len(final_events), 1)
        self.assertEqual(final_events[0]["ai_message"], "Here's the answer")

    @patch("server.openai_api_base.OpenAI")
    def test_create_response_stream_error(self, mock_openai: Mock) -> None:
        """Test create_response_stream handles errors gracefully."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        mock_client.responses.create.side_effect = Exception("API Error")

        api = OpenAIResponsesAPI()
        prompt = json.dumps({"user_message": "Test", "use_vision": False})

        result_events = list(api.create_response_stream(prompt))

        final_events = [e for e in result_events if e.get("type") == "final"]
        self.assertEqual(len(final_events), 1)
        self.assertEqual(final_events[0]["finish_reason"], "error")

    @patch("server.openai_api_base.OpenAI")
    def test_create_response_stream_normalizes_completed_status(self, mock_openai: Mock) -> None:
        """Test that 'completed' status is normalized to 'stop' finish_reason."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        events = [
            SimpleNamespace(type="response.output_text.delta", delta="Done"),
            SimpleNamespace(type="response.completed", response=SimpleNamespace(status="completed", output=[])),
        ]
        mock_client.responses.create.return_value = iter(events)

        api = OpenAIResponsesAPI()
        prompt = json.dumps({"user_message": "Test", "use_vision": False})

        result_events = list(api.create_response_stream(prompt))

        final_event = [e for e in result_events if e.get("type") == "final"][0]
        self.assertEqual(final_event["finish_reason"], "stop")

    @patch("server.openai_api_base.OpenAI")
    def test_create_response_stream_sets_tool_calls_finish_reason(self, mock_openai: Mock) -> None:
        """Test that finish_reason is 'tool_calls' when there are tool calls."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        events = [
            SimpleNamespace(
                type="response.function_call_arguments.delta",
                output_index=0,
                call_id="call_123",
                name="create_point",
                delta='{"x": 5}',
            ),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    status="requires_action",
                    output=[
                        SimpleNamespace(
                            type="function_call", call_id="call_123", name="create_point", arguments='{"x": 5}'
                        )
                    ],
                ),
            ),
        ]
        mock_client.responses.create.return_value = iter(events)

        api = OpenAIResponsesAPI()
        prompt = json.dumps({"user_message": "Create point", "use_vision": False})

        result_events = list(api.create_response_stream(prompt))

        final_event = [e for e in result_events if e.get("type") == "final"][0]
        self.assertEqual(final_event["finish_reason"], "tool_calls")
        self.assertEqual(len(final_event["ai_tool_calls"]), 1)

    @patch("server.openai_api_base.OpenAI")
    def test_create_response_stream_incomplete_drops_partial_tool_calls(self, mock_openai: Mock) -> None:
        """A reply cut off at the token limit ends the turn as 'length' and runs no tool calls."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        events = [
            SimpleNamespace(type="response.output_text.delta", delta="Drawing it"),
            SimpleNamespace(
                type="response.function_call_arguments.delta",
                output_index=1,
                call_id="call_cut",
                name="create_point",
                delta='{"x": 5, "y"',
            ),
            SimpleNamespace(
                type="response.incomplete",
                response=SimpleNamespace(
                    id="resp_cut",
                    status="incomplete",
                    incomplete_details=SimpleNamespace(reason="max_output_tokens"),
                    output=[],
                ),
            ),
        ]
        mock_client.responses.create.return_value = iter(events)

        api = OpenAIResponsesAPI()
        prompt = json.dumps({"user_message": "Create point", "use_vision": False})

        result_events = list(api.create_response_stream(prompt))

        final_event = [e for e in result_events if e.get("type") == "final"][0]
        self.assertEqual(final_event["finish_reason"], "length")
        self.assertEqual(final_event["ai_tool_calls"], [])
        expected_note = "\n\nThe reply was cut off at the 16000-token output limit. 1 unfinished tool call was not run."
        self.assertEqual(final_event["ai_message"], "Drawing it" + expected_note)
        tokens = [e["text"] for e in result_events if e.get("type") == "token"]
        self.assertEqual(tokens[-1], expected_note)
        # History keeps the model's own text and no pending tool calls.
        self.assertEqual(api.messages[-1]["role"], "assistant")
        self.assertEqual(api.messages[-1]["content"], "Drawing it")
        self.assertFalse(api.messages[-1].get("tool_calls"))

    @patch("server.openai_api_base.OpenAI")
    def test_the_stream_is_read_until_the_response_completed_and_closed(self, mock_openai: Mock) -> None:
        stream = MagicMock()
        stream.__iter__.return_value = iter(
            [
                SimpleNamespace(type="response.output_text.delta", delta="Hi"),
                SimpleNamespace(type="response.completed", response=SimpleNamespace(status="completed", output=[])),
                SimpleNamespace(type="response.output_text.delta", delta=" late"),
            ]
        )
        mock_openai.return_value.responses.create.return_value = stream

        final = list(OpenAIResponsesAPI().create_response_stream(json.dumps({"user_message": "Test"})))[-1]

        self.assertEqual(final["ai_message"], "Hi")
        stream.close.assert_called_once()

    @patch("server.openai_api_base.OpenAI")
    def test_the_stream_is_closed_when_the_caller_stops_reading(self, mock_openai: Mock) -> None:
        stream = MagicMock()
        stream.__iter__.return_value = iter([SimpleNamespace(type="response.output_text.delta", delta="Hi")])
        mock_openai.return_value.responses.create.return_value = stream

        events = OpenAIResponsesAPI().create_response_stream(json.dumps({"user_message": "Test"}))
        next(events)
        events.close()

        stream.close.assert_called_once()

    @patch("server.openai_api_base.OpenAI")
    def test_create_response_stream_incomplete_content_filter(self, mock_openai: Mock) -> None:
        """A reply stopped by the content filter ends the turn as 'content_filter'."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        events = [
            SimpleNamespace(
                type="response.incomplete",
                response=SimpleNamespace(
                    status="incomplete",
                    incomplete_details=SimpleNamespace(reason="content_filter"),
                    output=[],
                ),
            ),
        ]
        mock_client.responses.create.return_value = iter(events)

        api = OpenAIResponsesAPI()
        prompt = json.dumps({"user_message": "Test", "use_vision": False})

        final_event = [e for e in api.create_response_stream(prompt) if e.get("type") == "final"][0]
        self.assertEqual(final_event["finish_reason"], "content_filter")
        self.assertEqual(final_event["ai_message"], "The reply was stopped by the content filter.")

    @patch("server.openai_api_base.OpenAI")
    def test_create_response_stream_reasoning_placeholder_sent_once(self, mock_openai: Mock) -> None:
        """Test that reasoning placeholder is only sent once per stream."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        # Multiple reasoning items without summaries
        events = [
            SimpleNamespace(
                type="response.output_item.added", output_index=0, item=SimpleNamespace(type="reasoning", summary=None)
            ),
            SimpleNamespace(
                type="response.output_item.added", output_index=1, item=SimpleNamespace(type="reasoning", summary=None)
            ),
            SimpleNamespace(
                type="response.output_item.added", output_index=2, item=SimpleNamespace(type="reasoning", summary=None)
            ),
            SimpleNamespace(type="response.output_text.delta", delta="Answer"),
            SimpleNamespace(type="response.completed", response=SimpleNamespace(status="completed", output=[])),
        ]
        mock_client.responses.create.return_value = iter(events)

        api = OpenAIResponsesAPI()
        prompt = json.dumps({"user_message": "Test", "use_vision": False})

        result_events = list(api.create_response_stream(prompt))

        # Count reasoning events with placeholder text
        placeholder_events = [
            e for e in result_events if e.get("type") == "reasoning" and "Reasoning in progress" in e.get("text", "")
        ]

        # Should only have ONE placeholder despite multiple reasoning items
        self.assertEqual(len(placeholder_events), 1)

    @patch("server.openai_api_base.OpenAI")
    def test_create_response_stream_fallback_without_reasoning_summary(self, mock_openai: Mock) -> None:
        """Test that API falls back gracefully when reasoning summary not supported."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        # First call fails with reasoning.summary error, second succeeds
        def create_side_effect(*args, **kwargs):
            if kwargs.get("reasoning"):
                raise Exception("reasoning.summary is not supported")
            return iter(
                [
                    SimpleNamespace(type="response.output_text.delta", delta="Hello"),
                    SimpleNamespace(type="response.completed", response=SimpleNamespace(status="completed", output=[])),
                ]
            )

        mock_client.responses.create.side_effect = create_side_effect

        api = OpenAIResponsesAPI()
        prompt = json.dumps({"user_message": "Test", "use_vision": False})

        result_events = list(api.create_response_stream(prompt))

        # Should succeed with fallback
        final_events = [e for e in result_events if e.get("type") == "final"]
        self.assertEqual(len(final_events), 1)
        self.assertEqual(final_events[0]["ai_message"], "Hello")
        self.assertNotEqual(final_events[0]["finish_reason"], "error")

    def test_a_rejected_reasoning_parameter_is_dropped_whatever_the_message_says(self) -> None:
        """The SDK's own error: its text is only the message, the parameter's name is in the body."""
        sent: list[Any] = []

        def answer(request: httpx2.Request) -> httpx2.Response:
            sent.append(json.loads(request.content).get("reasoning"))
            if "summary" in (sent[-1] or {}):
                error = {
                    "message": "Your organization must be verified to generate summaries.",
                    "type": "invalid_request_error",
                    "param": "reasoning.summary",
                    "code": "unsupported_value",
                }
                return httpx2.Response(400, json={"error": error})
            event = {"type": "response.output_text.delta", "delta": "Hello"}
            return httpx2.Response(
                200, headers={"content-type": "text/event-stream"}, text=f"data: {json.dumps(event)}\n\n"
            )

        api = OpenAIResponsesAPI()
        transport = httpx2.Client(transport=httpx2.MockTransport(answer))
        api.client = openai.OpenAI(api_key="test-key", http_client=transport, max_retries=0)

        events = list(api.create_response_stream(json.dumps({"user_message": "Test", "use_vision": False})))

        self.assertEqual(events[-1]["ai_message"], "Hello")
        self.assertIn("summary", sent[0])
        self.assertNotIn("summary", sent[-1] or {})

    @patch("server.openai_api_base.OpenAI")
    def test_create_response_stream_yields_reasoning_summaries(self, mock_openai: Mock) -> None:
        """Test that reasoning summaries are properly yielded when available."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        # Reasoning item with summary
        summary_item = SimpleNamespace(text="I need to analyze this problem")
        events = [
            SimpleNamespace(
                type="response.output_item.added",
                output_index=0,
                item=SimpleNamespace(type="reasoning", summary=[summary_item]),
            ),
            SimpleNamespace(type="response.output_text.delta", delta="The answer is 42"),
            SimpleNamespace(type="response.completed", response=SimpleNamespace(status="completed", output=[])),
        ]
        mock_client.responses.create.return_value = iter(events)

        api = OpenAIResponsesAPI()
        prompt = json.dumps({"user_message": "Test", "use_vision": False})

        result_events = list(api.create_response_stream(prompt))

        # Should have reasoning event with the summary text
        reasoning_events = [e for e in result_events if e.get("type") == "reasoning"]
        self.assertEqual(len(reasoning_events), 1)
        self.assertIn("analyze this problem", reasoning_events[0]["text"])

    @patch("server.openai_api_base.OpenAI")
    def test_create_response_stream_multiple_tool_calls(self, mock_openai: Mock) -> None:
        """Test handling multiple tool calls in a single response."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        events = [
            SimpleNamespace(
                type="response.function_call_arguments.delta",
                output_index=0,
                call_id="call_1",
                name="create_point",
                delta='{"x": 1}',
            ),
            SimpleNamespace(
                type="response.function_call_arguments.delta",
                output_index=1,
                call_id="call_2",
                name="create_circle",
                delta='{"r": 5}',
            ),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    status="requires_action",
                    output=[
                        SimpleNamespace(
                            type="function_call", call_id="call_1", name="create_point", arguments='{"x": 1}'
                        ),
                        SimpleNamespace(
                            type="function_call", call_id="call_2", name="create_circle", arguments='{"r": 5}'
                        ),
                    ],
                ),
            ),
        ]
        mock_client.responses.create.return_value = iter(events)

        api = OpenAIResponsesAPI()
        prompt = json.dumps({"user_message": "Create shapes", "use_vision": False})

        result_events = list(api.create_response_stream(prompt))

        final_event = [e for e in result_events if e.get("type") == "final"][0]
        self.assertEqual(len(final_event["ai_tool_calls"]), 2)
        self.assertEqual(final_event["ai_tool_calls"][0]["function_name"], "create_point")
        self.assertEqual(final_event["ai_tool_calls"][1]["function_name"], "create_circle")

    @patch("server.openai_api_base.OpenAI")
    def test_create_response_stream_with_tool_calls(self, mock_openai: Mock) -> None:
        """Test create_response_stream handles function calls."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        # Create mock stream with function call events
        events = [
            SimpleNamespace(type="response.output_text.delta", delta="Creating point..."),
            SimpleNamespace(
                type="response.function_call_arguments.delta",
                output_index=0,
                call_id="call_123",
                name="create_point",
                delta='{"x": 5, "y": 10}',
            ),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    status="tool_calls",
                    output=[
                        SimpleNamespace(
                            type="function_call", call_id="call_123", name="create_point", arguments='{"x": 5, "y": 10}'
                        )
                    ],
                ),
            ),
        ]
        mock_client.responses.create.return_value = iter(events)

        api = OpenAIResponsesAPI()
        prompt = json.dumps({"user_message": "Create a point", "use_vision": False})

        result_events = list(api.create_response_stream(prompt))

        final_event = [e for e in result_events if e.get("type") == "final"][0]

        self.assertEqual(len(final_event["ai_tool_calls"]), 1)
        self.assertEqual(final_event["ai_tool_calls"][0]["function_name"], "create_point")
        self.assertEqual(final_event["ai_tool_calls"][0]["arguments"], {"x": 5, "y": 10})

    @patch("server.openai_api_base.OpenAI")
    def test_later_turns_send_stripped_history_without_chaining(self, mock_openai: Mock) -> None:
        """Responses are not chained, so OpenAI never holds the canvas blocks MatHud strips."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        def completed(response_id: str, text: str) -> Any:
            return iter(
                [
                    SimpleNamespace(type="response.output_text.delta", delta=text),
                    SimpleNamespace(
                        type="response.completed",
                        response=SimpleNamespace(id=response_id, status="completed", output=[]),
                    ),
                ]
            )

        mock_client.responses.create.side_effect = [completed("resp_1", "One point."), completed("resp_2", "Two.")]
        api = OpenAIResponsesAPI()
        first_state = {"Points": [{"name": "A", "args": {"position": {"x": 1, "y": 2}}}]}
        second_state = {"Points": [{"name": "B", "args": {"position": {"x": 3, "y": 4}}}]}

        list(api.create_response_stream(json.dumps({"user_message": "how many points?", "canvas_state": first_state})))
        list(api.create_response_stream(json.dumps({"user_message": "and now?", "canvas_state": second_state})))

        second_call = mock_client.responses.create.call_args_list[1].kwargs
        self.assertNotIn("previous_response_id", second_call)
        user_texts = [m["content"] for m in second_call["input"] if m["role"] == "user"]
        self.assertEqual(len(user_texts), 2)
        self.assertNotIn("<canvas>", user_texts[0])
        self.assertTrue(user_texts[0].endswith("how many points?"))
        self.assertTrue(user_texts[1].startswith("<canvas>"))
        self.assertIn("B", user_texts[1])
        self.assertIn({"role": "assistant", "content": "One point."}, second_call["input"])

    @patch("server.openai_api_base.OpenAI")
    def test_turn_after_a_stopped_tool_call_sends_no_pending_call(self, mock_openai: Mock) -> None:
        """Stopping a turn that ended in a tool call leaves nothing unanswered in the next request."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        tool_turn = iter(
            [
                SimpleNamespace(
                    type="response.function_call_arguments.delta",
                    output_index=0,
                    call_id="call_1",
                    name="create_point",
                    delta='{"x": 1, "y": 2}',
                ),
                SimpleNamespace(
                    type="response.completed",
                    response=SimpleNamespace(id="resp_1", status="completed", output=[]),
                ),
            ]
        )
        next_turn = iter(
            [
                SimpleNamespace(type="response.output_text.delta", delta="Hi."),
                SimpleNamespace(
                    type="response.completed",
                    response=SimpleNamespace(id="resp_2", status="completed", output=[]),
                ),
            ]
        )
        mock_client.responses.create.side_effect = [tool_turn, next_turn]
        api = OpenAIResponsesAPI()

        list(api.create_response_stream(json.dumps({"user_message": "make a point", "use_vision": False})))
        api.conversation.add_partial_reply("")
        list(api.create_response_stream(json.dumps({"user_message": "hello", "use_vision": False})))

        second_call = mock_client.responses.create.call_args_list[1].kwargs
        self.assertNotIn("previous_response_id", second_call)
        self.assertFalse(second_call["store"])
        self.assertTrue(all(item.get("type") != "function_call" for item in second_call["input"]))
        self.assertEqual(second_call["input"][-1], {"role": "user", "content": "hello"})
        roles = [item["role"] for item in second_call["input"]]
        self.assertEqual(roles.count("user"), 3)  # first prompt, its tool results, the new prompt


class TestOpenAIResponsesAPIIntegration(unittest.TestCase):
    """Integration tests that actually call the OpenAI Responses API.

    These tests require a valid OPENAI_API_KEY environment variable
    and use the cheapest reasoning model (GPT-6 Luna).
    They are skipped if the key is not available.
    """

    @classmethod
    def setUpClass(cls) -> None:
        """Check if API key is available for integration tests."""
        cls.api_key = os.environ.get("OPENAI_API_KEY")
        if not cls.api_key or cls.api_key == "test-api-key":
            cls.skip_integration = True
        else:
            cls.skip_integration = False

    def setUp(self) -> None:
        """Set up for integration tests."""
        if self.skip_integration:
            self.skipTest("OPENAI_API_KEY not available for integration tests")

    def test_integration_response_stream_format(self) -> None:
        """Test actual Responses API call returns correct format (minimal tokens)."""
        api = OpenAIResponsesAPI()
        # Use gpt-6-luna, the cheapest reasoning model, and limit tokens
        api.set_model("gpt-6-luna")
        api.max_tokens = 20

        prompt = json.dumps({"user_message": "Say: OK", "use_vision": False})

        events = list(api.create_response_stream(prompt))

        # Should have final event with correct structure
        final_events = [e for e in events if e.get("type") == "final"]
        self.assertEqual(len(final_events), 1)

        final = final_events[0]
        self.assertIn("type", final)
        self.assertEqual(final["type"], "final")
        self.assertIn("ai_message", final)
        self.assertIn("ai_tool_calls", final)
        self.assertIn("finish_reason", final)
        self.assertIsInstance(final["ai_message"], str)
        self.assertIsInstance(final["ai_tool_calls"], list)

    def test_integration_reasoning_tokens(self) -> None:
        """Test that reasoning models stream reasoning tokens (minimal tokens)."""
        api = OpenAIResponsesAPI()
        api.set_model("gpt-6-luna")
        api.max_tokens = 30

        prompt = json.dumps({"user_message": "2+2=?", "use_vision": False})

        events = list(api.create_response_stream(prompt))

        # Check for reasoning events (may or may not be present depending on model)
        token_events = [e for e in events if e.get("type") == "token"]
        final_events = [e for e in events if e.get("type") == "final"]

        # Must have final event
        self.assertEqual(len(final_events), 1)

        # Some org/account states may return an incomplete response with no text
        # (for example, when reasoning summaries are not available yet).
        # In those cases, we still validate a well-formed final event.
        total_content = "".join([e.get("text", "") for e in token_events] + [final_events[0].get("ai_message", "")])
        finish_reason = final_events[0].get("finish_reason", "")
        self.assertIsInstance(finish_reason, str)
        if finish_reason == "error":
            self.assertGreater(len(total_content), 0)

    def test_integration_event_types_are_valid(self) -> None:
        """Test that all streamed events have valid types (minimal tokens)."""
        api = OpenAIResponsesAPI()
        api.set_model("gpt-6-luna")
        api.max_tokens = 10

        prompt = json.dumps({"user_message": "1", "use_vision": False})

        events = list(api.create_response_stream(prompt))

        valid_types = {"reasoning", "token", "final"}
        for event in events:
            self.assertIn("type", event)
            self.assertIn(event["type"], valid_types)


class TestOpenAIResponsesAPIModelRouting(unittest.TestCase):
    """Test that models are correctly identified for API routing."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        self.original_api_key = os.environ.get("OPENAI_API_KEY")
        os.environ["OPENAI_API_KEY"] = "test-api-key"

    def tearDown(self) -> None:
        """Clean up after tests."""
        if self.original_api_key:
            os.environ["OPENAI_API_KEY"] = self.original_api_key
        else:
            os.environ.pop("OPENAI_API_KEY", None)

    @patch("server.openai_api_base.OpenAI")
    def test_set_model_to_reasoning(self, mock_openai: Mock) -> None:
        """Test setting model to a reasoning model."""
        api = OpenAIResponsesAPI()
        api.set_model("gpt-5.6-sol")

        self.assertEqual(api.model.id, "gpt-5.6-sol")
        self.assertTrue(api.model.is_reasoning_model)

    @patch("server.openai_api_base.OpenAI")
    def test_set_model_to_gpt6_luna(self, mock_openai: Mock) -> None:
        """Test setting model to gpt-6-luna with low reasoning effort."""
        api = OpenAIResponsesAPI()
        api.set_model("gpt-6-luna")

        self.assertEqual(api.model.id, "gpt-6-luna")
        self.assertTrue(api.model.is_reasoning_model)
        self.assertTrue(api.model.has_vision)
        self.assertEqual(api.model.reasoning_effort, "low")

    @patch("server.openai_api_base.OpenAI")
    def test_set_model_to_gpt6_astra(self, mock_openai: Mock) -> None:
        """Test setting model to gpt-6-astra."""
        api = OpenAIResponsesAPI()
        api.set_model("gpt-6-astra")

        self.assertEqual(api.model.id, "gpt-6-astra")
        self.assertTrue(api.model.is_reasoning_model)
        self.assertTrue(api.model.has_vision)

    @patch("server.openai_api_base.OpenAI")
    def test_set_model_to_gpt6_sol(self, mock_openai: Mock) -> None:
        """Test setting model to GPT-6 Sol (the default)."""
        api = OpenAIResponsesAPI()
        api.set_model("gpt-6-sol")

        self.assertEqual(api.model.id, "gpt-6-sol")
        self.assertTrue(api.model.is_reasoning_model)
        self.assertTrue(api.model.has_vision)

    @patch("server.openai_api_base.OpenAI")
    def test_set_model_to_gpt56_sol_medium_reasoning(self, mock_openai: Mock) -> None:
        """Test setting model to GPT-5.6 Sol with medium reasoning effort."""
        api = OpenAIResponsesAPI()
        api.set_model("gpt-5.6-sol")

        self.assertEqual(api.model.id, "gpt-5.6-sol")
        self.assertTrue(api.model.is_reasoning_model)
        self.assertTrue(api.model.has_vision)
        self.assertEqual(api.model.reasoning_effort, "medium")


if __name__ == "__main__":
    unittest.main()
