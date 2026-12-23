"""Tests for the history and tools as the Responses API takes them (server/responses_input.py)."""

from __future__ import annotations

import unittest
from typing import Any, Dict, List

from server.conversation.conversation import TOOL_RESULT_PLACEHOLDER
from server.responses_input import responses_content, responses_input, responses_tools

IMAGE_URL = "data:image/png;base64,abc"


def _tool_call_message() -> Dict[str, Any]:
    function = {"name": "create_point", "arguments": '{"x": 5}'}
    return {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "function": function}]}


class TestResponsesInput(unittest.TestCase):
    def test_developer_becomes_system(self) -> None:
        self.assertEqual(
            responses_input([{"role": "developer", "content": "Be brief."}]),
            [{"role": "system", "content": "Be brief."}],
        )

    def test_tool_calls_and_results_become_text(self) -> None:
        messages = [
            _tool_call_message(),
            {"role": "tool", "tool_call_id": "call_1", "content": "Point created at (5, 0)"},
            {"role": "user", "content": "Thanks"},
        ]
        self.assertEqual(
            responses_input(messages),
            [
                {
                    "role": "assistant",
                    "content": 'I called the following functions: Called create_point with {"x": 5}',
                },
                {"role": "user", "content": "Function results: Point created at (5, 0)"},
                {"role": "user", "content": "Thanks"},
            ],
        )

    def test_text_written_with_tool_calls_is_kept(self) -> None:
        call = {**_tool_call_message(), "content": "Let me draw it."}
        result = {"role": "tool", "tool_call_id": "call_1", "content": "ok"}
        spoken = {"role": "assistant", "content": "Let me draw it."}

        self.assertEqual(responses_input([call]), [spoken])
        self.assertEqual(responses_input([call, result])[0], spoken)
        self.assertEqual(len(responses_input([call, result])), 3)

    def test_calls_without_a_result_are_left_out(self) -> None:
        placeholder = {"role": "tool", "tool_call_id": "call_1", "content": TOOL_RESULT_PLACEHOLDER}
        for messages in ([_tool_call_message()], [_tool_call_message(), placeholder]):
            with self.subTest(count=len(messages)):
                self.assertEqual(responses_input(messages), [])


class TestResponsesTools(unittest.TestCase):
    def test_function_is_flattened(self) -> None:
        parameters = {"type": "object", "properties": {"x": {"type": "number"}}}
        function = {"name": "create_point", "description": "Create a point", "parameters": parameters}
        self.assertEqual(
            responses_tools([{"type": "function", "function": function}]), [{"type": "function", **function}]
        )


class TestResponsesContent(unittest.TestCase):
    def test_text_stays_as_it_is(self) -> None:
        self.assertEqual(responses_content("plain text"), "plain text")

    def test_text_and_images(self) -> None:
        content = [
            {"type": "text", "text": "Look at this:"},
            {"type": "image_url", "image_url": {"url": IMAGE_URL}},
            {"type": "text", "text": "What do you see?"},
        ]
        self.assertEqual(
            responses_content(content),
            [
                {"type": "input_text", "text": "Look at this:"},
                {"type": "input_image", "image_url": IMAGE_URL},
                {"type": "input_text", "text": "What do you see?"},
            ],
        )

    def test_other_parts_stay_as_they_are(self) -> None:
        content: List[Any] = [{"type": "custom", "data": "value"}, "string item", 123]
        self.assertEqual(responses_content(content), content)


if __name__ == "__main__":
    unittest.main()
