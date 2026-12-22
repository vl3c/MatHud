"""
Tests for what a provider's stream tells the client besides text.

- ``activity`` events while the model writes reasoning or tool calls that are not shown,
  so the client does not give up on a model that thinks for more than a minute.
- Failures reported inside the stream end the turn as an error with a visible message.
- The user's images stay in the history until the turn that uses them ends.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List
from unittest.mock import MagicMock, patch

import httpx2
import pytest
from openai import OpenAI

from server_tests.test_anthropic_stop_reasons import (
    _AnthropicTransportTest,
    _sse,
    _text_block,
    _thinking_block,
    _tool_block,
)
from server.ai_model import AIModel
from server.openai_api_base import OpenAIAPIBase
from server.replies.stream_events import StreamHeartbeat
from server.openai_responses_api import OpenAIResponsesAPI
from server.providers.local.local_agent_api import LocalAgentAPI
from server.providers.openrouter_api import OpenRouterAPI

IMAGE = "data:image/png;base64,AAAA"
Event = Dict[str, Any]


def _types(events: List[Event]) -> List[str]:
    return [str(event.get("type")) for event in events]


def _streamed_text(events: List[Event]) -> str:
    return "".join(str(event["text"]) for event in events if event.get("type") == "token")


def _user_prompt(text: str = "hi", **extra: Any) -> str:
    return json.dumps({"user_message": text, "use_vision": False, **extra})


def _results_prompt(call_id: str) -> str:
    return json.dumps({"tool_call_results": json.dumps([{"tool_call_id": call_id, "result": {"ok": 1}}])})


class TestStreamHeartbeat:
    def test_beats_at_most_once_per_interval(self) -> None:
        now = [0.0]
        heartbeat = StreamHeartbeat(clock=lambda: now[0])
        sent = []
        for now[0] in (0.0, 1.0, 4.9, 5.0, 6.0, 30.0):
            sent.append(len(list(heartbeat.beat())))
        assert sent == [1, 0, 0, 1, 0, 1]

    def test_text_lets_the_next_beat_through(self) -> None:
        heartbeat = StreamHeartbeat(clock=lambda: 0.0)
        assert len(list(heartbeat.beat())) == 1
        heartbeat.text_sent()
        assert len(list(heartbeat.beat())) == 1

    def test_forced_beat_is_always_sent(self) -> None:
        heartbeat = StreamHeartbeat(clock=lambda: 0.0)
        assert list(heartbeat.beat()) == [{"type": "activity"}]
        assert list(heartbeat.beat()) == []
        assert list(heartbeat.beat(force=True)) == [{"type": "activity"}]


def _chat_chunk(delta: Dict[str, Any], finish_reason: Any = None) -> str:
    chunk = {
        "id": "c",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(chunk)}\n\n"


def _tool_delta(arguments: str) -> Dict[str, Any]:
    return {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "f", "arguments": arguments}}]}


def _local_api() -> LocalAgentAPI:
    return LocalAgentAPI(model=AIModel("qwen", has_vision=False, provider="local_agent"), tools=[])


def _openrouter_api() -> OpenRouterAPI:
    with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}):
        return OpenRouterAPI(model=AIModel.from_identifier("google/gemini-3.8-flash"), tools=[])


def _replying(api: Any, *bodies: str) -> Any:
    """``api`` with a client whose successive requests stream ``bodies``; sent messages go to ``api.sent``."""
    queue = list(bodies)
    api.sent = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        api.sent.append(json.loads(request.content)["messages"])
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=queue.pop(0))

    http_client = httpx2.Client(transport=httpx2.MockTransport(handle))
    api.client = OpenAI(api_key="k", base_url="http://mock/v1", http_client=http_client, max_retries=0)
    return api


@pytest.mark.parametrize("make_api", [_local_api, _openrouter_api])
class TestChatCompletionsStream:
    def test_reasoning_is_reported_as_activity(self, make_api: Any) -> None:
        body = (
            _chat_chunk({"reasoning_content": "Let me "})
            + _chat_chunk({"reasoning_content": "think"})
            + _chat_chunk({"content": "42"})
            + _chat_chunk({}, "stop")
            + "data: [DONE]\n\n"
        )
        events = list(_replying(make_api(), body).create_chat_completion_stream(_user_prompt()))
        assert _types(events) == ["activity", "token", "final"]
        assert events[-1]["ai_message"] == "42"

    def test_tool_call_arguments_are_reported_as_activity(self, make_api: Any) -> None:
        body = _chat_chunk(_tool_delta('{"a":')) + _chat_chunk(_tool_delta("1}")) + _chat_chunk({}, "tool_calls")
        events = list(_replying(make_api(), body).create_chat_completion_stream(_user_prompt()))
        assert _types(events) == ["activity", "final"]
        assert events[-1]["ai_tool_calls"][0]["arguments"] == {"a": 1}

    def test_error_after_partial_text_is_shown(self, make_api: Any) -> None:
        body = _chat_chunk({"content": "The answer"}) + 'data: {"error": {"message": "overloaded"}}\n\n'
        events = list(_replying(make_api(), body).create_chat_completion_stream(_user_prompt()))
        assert events[-1]["finish_reason"] == "error"
        assert _streamed_text(events) == "The answer\n\nThe AI provider reported an error: overloaded"

    def test_error_before_any_text_is_left_to_the_final_event(self, make_api: Any) -> None:
        events = list(
            _replying(make_api(), 'data: {"error": {"message": "x"}}\n\n').create_chat_completion_stream("hi")
        )
        assert events[-1]["finish_reason"] == "error"
        assert _streamed_text(events) == "\n"


def test_encrypted_reasoning_is_reported_as_activity() -> None:
    encrypted = {"reasoning_details": [{"type": "reasoning.encrypted", "data": "x", "index": 0}]}
    body = _chat_chunk(encrypted) + _chat_chunk({"content": "42"}) + _chat_chunk({}, "stop") + "data: [DONE]\n\n"
    events = list(_replying(_openrouter_api(), body).create_chat_completion_stream(_user_prompt()))
    assert _types(events) == ["activity", "token", "final"]


class TestAnthropicStream(_AnthropicTransportTest):
    def test_thinking_and_tool_input_are_reported_as_activity(self) -> None:
        api = self._make_api()
        self._queue_stream(_sse(_thinking_block(0) + _text_block(1, "ok"), "end_turn"))
        self.assertEqual(_types(list(api.create_chat_completion_stream("Hi"))), ["activity", "token", "final"])

        # The start of a block always counts: a thinking block may stay silent until its end
        self._queue_stream(_sse(_thinking_block(0) + _tool_block(1, "t", '{"x": 1}'), "tool_use"))
        events = list(api.create_chat_completion_stream("Hi"))
        self.assertEqual(_types(events), ["activity", "activity", "final"])


def _responses_api(*streams: List[SimpleNamespace]) -> OpenAIResponsesAPI:
    with patch("server.openai_api_base.OpenAI"), patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
        api = OpenAIResponsesAPI()
    queue = list(streams)
    api.sent = []  # type: ignore[attr-defined]

    def create(**kwargs: Any) -> Iterator[SimpleNamespace]:
        api.sent.append(copy.deepcopy(kwargs["input"]))  # type: ignore[attr-defined]
        return iter(queue.pop(0))

    api.client = MagicMock()
    api.client.responses.create.side_effect = create
    return api


def _event(kind: str, **fields: Any) -> SimpleNamespace:
    return SimpleNamespace(type=kind, **fields)


def _completed(*output: SimpleNamespace) -> SimpleNamespace:
    return _event("response.completed", response=SimpleNamespace(status="completed", usage=None, output=list(output)))


class TestResponsesStream:
    @pytest.mark.parametrize(
        "failure",
        [
            _event("error", code="rate_limit_exceeded", message="Slow down"),
            _event("response.failed", response=SimpleNamespace(error=SimpleNamespace(code="x", message="Slow down"))),
        ],
    )
    def test_reported_failure_ends_the_turn_as_an_error(self, failure: SimpleNamespace) -> None:
        api = _responses_api([failure])
        events = list(api.create_response_stream(_user_prompt()))
        assert events[-1]["finish_reason"] == "error"
        assert events[-1]["ai_message"] == "The AI provider reported an error: Slow down"
        assert api.messages[-1]["role"] == "user"  # no empty reply is stored

    def test_failure_after_partial_text_is_shown(self) -> None:
        events = list(
            _responses_api(
                [_event("response.output_text.delta", delta="Half"), _event("error", code="server_error", message=None)]
            ).create_response_stream(_user_prompt())
        )
        assert _streamed_text(events) == "Half\n\nThe AI provider reported an error: server_error"

    def test_failure_without_details(self) -> None:
        events = list(
            _responses_api([_event("response.failed", response=SimpleNamespace(error=None))]).create_response_stream(
                "x"
            )
        )
        assert events[-1]["ai_message"] == "The AI provider reported an error: the reply failed without a reason."

    def test_refusal_is_shown_as_the_reply(self) -> None:
        api = _responses_api([_event("response.refusal.delta", delta="I can't help with that."), _completed()])
        events = list(api.create_response_stream(_user_prompt()))
        assert events[-1]["ai_message"] == "I can't help with that."
        assert events[-1]["finish_reason"] == "stop"

    def test_reasoning_summaries_are_streamed(self) -> None:
        events = list(
            _responses_api(
                [
                    _event("response.reasoning_summary_text.delta", delta="First"),
                    _event("response.reasoning_summary_text.done", text="First"),
                    _event("response.reasoning_summary_text.delta", delta="Second"),
                    _event("response.output_text.delta", delta="ok"),
                    _completed(),
                ]
            ).create_response_stream(_user_prompt())
        )
        assert "".join(e["text"] for e in events if e["type"] == "reasoning") == "First\n\nSecond"

    def test_tool_call_arguments_are_reported_as_activity(self) -> None:
        call = SimpleNamespace(type="function_call", call_id="c1", name="f", arguments="{}")
        events = list(
            _responses_api(
                [
                    _event("response.output_item.added", item=call, output_index=0),
                    _event("response.function_call_arguments.delta", output_index=0, delta="{}"),
                    _completed(call),
                ]
            ).create_response_stream(_user_prompt())
        )
        assert _types(events) == ["activity", "final"]

    def test_silent_reasoning_after_text_is_reported_as_activity(self) -> None:
        reasoning = _event("response.output_item.added", item=SimpleNamespace(type="reasoning", summary=[]))
        text = _event("response.output_text.delta", delta="ok")
        events = list(_responses_api([reasoning, text, reasoning, _completed()]).create_response_stream(_user_prompt()))
        assert _types(events) == ["activity", "reasoning", "token", "activity", "final"]


def _has_image(messages: List[Dict[str, Any]]) -> bool:
    return IMAGE in json.dumps(messages)


class TestImagesLastTheWholeTurn:
    """The client sends a message's images once; the model may need them after its first tool call."""

    def test_chat_completions(self) -> None:
        tool_reply = _chat_chunk(_tool_delta("{}")) + _chat_chunk({}, "tool_calls")
        answer = _chat_chunk({"content": "done"}) + _chat_chunk({}, "stop")
        api = _replying(_openrouter_api(), tool_reply, tool_reply, answer, answer)
        list(api.create_chat_completion_stream(_user_prompt("Trace this", attached_images=[IMAGE])))
        list(api.create_chat_completion_stream(_results_prompt("c1")))
        list(api.create_chat_completion_stream(_results_prompt("c1")))
        list(api.create_chat_completion_stream(_user_prompt("Thanks")))
        assert [_has_image(messages) for messages in api.sent] == [True, True, True, False]

    def test_responses_api(self) -> None:
        call = SimpleNamespace(type="function_call", call_id="c1", name="f", arguments="{}")
        text = _event("response.output_text.delta", delta="done")
        api = _responses_api([_completed(call)], [text, _completed()], [text, _completed()])
        list(api.create_response_stream(_user_prompt("Trace this", attached_images=[IMAGE])))
        list(api.create_response_stream(_results_prompt("c1")))
        list(api.create_response_stream(_user_prompt("Thanks")))
        assert [_has_image(messages) for messages in api.sent] == [True, True, False]  # type: ignore[attr-defined]

    def test_images_of_a_turn_stopped_after_a_tool_round_are_dropped(self) -> None:
        tool_reply = _chat_chunk(_tool_delta("{}")) + _chat_chunk({}, "tool_calls")
        answer = _chat_chunk({"content": "done"}) + _chat_chunk({}, "stop")
        api = _replying(_openrouter_api(), tool_reply, answer)
        generation = api.conversation.begin_turn()
        list(api.create_chat_completion_stream(_user_prompt("Trace", attached_images=[IMAGE]), generation))
        assert api.conversation.abandon_turn(api.conversation.turn_token, "")
        generation = api.conversation.begin_turn()
        list(api.create_chat_completion_stream(_user_prompt("Something else"), generation))
        assert [_has_image(messages) for messages in api.sent] == [True, False]

    def test_images_of_a_turn_stopped_before_any_reply_are_kept(self) -> None:
        answer = _chat_chunk({"content": "done"}) + _chat_chunk({}, "stop")
        api = _replying(_openrouter_api(), answer, answer)
        api.create_chat_completion_stream(_user_prompt("Trace", attached_images=[IMAGE]), api.conversation.begin_turn())
        assert api.conversation.abandon_turn(api.conversation.turn_token, "")
        list(api.create_chat_completion_stream(_user_prompt("the red curve"), api.conversation.begin_turn()))
        assert _has_image(api.sent[0])

    def test_images_of_earlier_turns_are_dropped_while_a_turn_runs(self) -> None:
        with patch("server.openai_api_base.OpenAI"), patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            api = OpenAIAPIBase()

        def message(text: str) -> Dict[str, Any]:
            image = {"type": "image_url", "image_url": {"url": IMAGE}}
            return {"role": "user", "content": [{"type": "text", "text": text}, image]}

        reply = {"role": "assistant", "content": "ok"}
        results = {"role": "tool", "tool_call_id": "c", "content": "x"}
        api.conversation.messages = [message("earlier"), reply, message("now"), reply, results]
        api.conversation.clean_up()
        assert api.messages[0]["content"] == "earlier"
        assert _has_image(api.messages[1:])

    def test_images_of_an_unanswered_message_last_through_the_next_turn(self) -> None:
        tool_reply = _chat_chunk(_tool_delta("{}")) + _chat_chunk({}, "tool_calls")
        answer = _chat_chunk({"content": "done"}) + _chat_chunk({}, "stop")
        api = _replying(_openrouter_api(), tool_reply, tool_reply, answer, answer)
        api.create_chat_completion_stream(
            _user_prompt("Trace this", attached_images=[IMAGE]), api.conversation.begin_turn()
        )
        assert api.conversation.abandon_turn(api.conversation.turn_token, "")
        list(api.create_chat_completion_stream(_user_prompt("try again"), api.conversation.begin_turn()))
        list(api.create_chat_completion_stream(_results_prompt("c1")))
        list(api.create_chat_completion_stream(_results_prompt("c1")))
        list(api.create_chat_completion_stream(_user_prompt("Thanks"), api.conversation.begin_turn()))
        assert [_has_image(messages) for messages in api.sent] == [True, True, True, False]
