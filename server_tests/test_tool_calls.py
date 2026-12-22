"""Tests for collecting, storing and sending a reply's tool calls (server/replies/tool_calls.py)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from server.replies.tool_calls import (
    ToolCallAccumulator,
    assistant_message,
    tool_calls_for_client,
    tool_calls_of_message,
    with_ids,
)

POINT_CALL = {"id": "call_1", "function": {"name": "create_point", "arguments": '{"x": 1, "y": 2}'}}


class TestToolCallAccumulator(unittest.TestCase):
    def setUp(self) -> None:
        self.accumulator = ToolCallAccumulator()

    def test_fragments_of_one_index_make_one_call(self) -> None:
        self.accumulator.add(2, call_id="call_1", name="create_point", arguments='{"x":')
        self.accumulator.add(2, arguments=" 1}")

        self.assertEqual(
            self.accumulator.calls(),
            [{"id": "call_1", "function": {"name": "create_point", "arguments": '{"x": 1}'}}],
        )

    def test_calls_come_in_index_order(self) -> None:
        self.accumulator.add(1, call_id="call_2", name="func2")
        self.accumulator.add(0, call_id="call_1", name="func1")

        self.assertEqual([call["id"] for call in self.accumulator.calls()], ["call_1", "call_2"])

    def test_chat_deltas_as_objects(self) -> None:
        first = SimpleNamespace(index=0, id="call_1", function=SimpleNamespace(name="create_point", arguments='{"x":'))
        second = SimpleNamespace(index=0, id=None, function=SimpleNamespace(name=None, arguments=" 1}"))

        self.accumulator.add_chat_deltas([first])
        self.accumulator.add_chat_deltas([second])

        call = self.accumulator.calls()[0]
        self.assertEqual((call["id"], call["function"]["arguments"]), ("call_1", '{"x": 1}'))

    def test_chat_deltas_as_dicts_skipping_malformed_ones(self) -> None:
        self.accumulator.add_chat_deltas(
            [
                {"index": 1, "id": "call_dict", "function": {"name": "draw_line", "arguments": '{"x1":'}},
                {"index": 1, "function": {"arguments": " 0}"}},
                "invalid-delta",
            ]
        )

        self.assertEqual(
            self.accumulator.calls(),
            [{"id": "call_dict", "function": {"name": "draw_line", "arguments": '{"x1": 0}'}}],
        )

    def test_chat_delta_without_a_valid_index_is_the_first_call(self) -> None:
        for index in (None, "bad"):
            with self.subTest(index=index):
                accumulator = ToolCallAccumulator()
                accumulator.add_chat_deltas([{"index": 0, "id": "call_1", "function": {"arguments": "{"}}])
                accumulator.add_chat_deltas([{"index": index, "function": {"arguments": "}"}}])
                self.assertEqual([call["function"]["arguments"] for call in accumulator.calls()], ["{}"])

    def test_add_if_missing_keeps_a_streamed_call(self) -> None:
        self.accumulator.add(0, "call_streamed", "create_point", '{"x":')

        self.accumulator.add_if_missing(0, "call_other", "create_point", " 1}")
        self.accumulator.add_if_missing(1, "call_new", "create_circle", '{"radius": 10}')

        streamed, new = self.accumulator.calls()
        self.assertEqual((streamed["id"], streamed["function"]["arguments"]), ("call_streamed", '{"x":'))
        self.assertEqual((new["id"], new["function"]["arguments"]), ("call_new", '{"radius": 10}'))

    def test_discard(self) -> None:
        self.accumulator.add(0, "call_1", "create_point")
        self.accumulator.discard(0)
        self.accumulator.discard(5)

        self.assertEqual(self.accumulator.calls(), [])


class TestWholeMessages(unittest.TestCase):
    def test_tool_calls_of_message(self) -> None:
        function = SimpleNamespace(**POINT_CALL["function"])
        self.assertEqual(tool_calls_of_message([SimpleNamespace(id="call_1", function=function)]), [POINT_CALL])
        self.assertEqual(tool_calls_of_message(None), [])

    def test_calls_without_an_id_get_one_from_their_position(self) -> None:
        calls = with_ids([POINT_CALL, {**POINT_CALL, "id": None}, {**POINT_CALL, "id": ""}])
        self.assertEqual([call["id"] for call in calls], ["call_1", "call_1", "call_2"])


class TestAssistantMessage(unittest.TestCase):
    def test_text_only(self) -> None:
        self.assertEqual(assistant_message("Hello!", []), {"role": "assistant", "content": "Hello!"})

    def test_with_tool_calls(self) -> None:
        self.assertEqual(
            assistant_message("Creating a point...", [POINT_CALL]),
            {
                "role": "assistant",
                "content": "Creating a point...",
                "tool_calls": [{"id": "call_1", "type": "function", "function": POINT_CALL["function"]}],
            },
        )

    def test_null_content_is_kept_only_with_tool_calls(self) -> None:
        self.assertIsNone(assistant_message(None, [POINT_CALL])["content"])
        self.assertEqual(assistant_message(None, [])["content"], "")


class TestToolCallsForClient(unittest.TestCase):
    def test_arguments_are_read(self) -> None:
        self.assertEqual(
            tool_calls_for_client([POINT_CALL]),
            [{"id": "call_1", "function_name": "create_point", "arguments": {"x": 1, "y": 2}}],
        )

    def test_unreadable_arguments_become_an_empty_object(self) -> None:
        for arguments in ("invalid json", "", None):
            with self.subTest(arguments=arguments):
                calls = tool_calls_for_client([{"id": "call_1", "function": {"name": "f", "arguments": arguments}}])
                self.assertEqual(calls[0]["arguments"], {})


if __name__ == "__main__":
    unittest.main()
