"""Tests for reading Chat Completions stream chunks (server/replies/chat_stream_reader.py)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any, Dict, List

from server.replies.chat_stream_reader import ChatStreamReader
from server.response_metrics import ResponseMetricsTracker
from server.replies.streamed_reply import StreamedReply


class TestChatStreamReader(unittest.TestCase):
    def setUp(self) -> None:
        metrics = ResponseMetricsTracker(provider="test", model="test", api="chat_completions")
        self.reply = StreamedReply(metrics)
        self.reader = ChatStreamReader(self.reply)

    def _read(self, chunk: Any) -> List[Dict[str, Any]]:
        return list(self.reader.read(chunk))

    def test_chunks_without_a_choice_are_skipped(self) -> None:
        for chunk in (SimpleNamespace(), SimpleNamespace(choices=None), SimpleNamespace(choices=[])):
            self.assertEqual(self._read(chunk), [])

    def test_only_text_content_is_sent(self) -> None:
        for content, expected in ((None, []), (123, []), ("", []), ("ok", [{"type": "token", "text": "ok"}])):
            with self.subTest(content=content):
                choice = SimpleNamespace(delta=SimpleNamespace(content=content), finish_reason=None)
                self.assertEqual(self._read(SimpleNamespace(choices=[choice])), expected)
        self.assertEqual(self.reply.text, "ok")

    def test_the_last_finish_reason_given_is_kept(self) -> None:
        for finish_reason in ("stop", None):
            self._read(SimpleNamespace(choices=[SimpleNamespace(delta=None, finish_reason=finish_reason)]))
        self.assertEqual(self.reply.finish_reason, "stop")


if __name__ == "__main__":
    unittest.main()
