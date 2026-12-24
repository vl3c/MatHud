"""Switching to a model of another provider in the middle of a chat keeps the conversation."""

from __future__ import annotations

import json
import os
import unittest
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import httpx2
import openai

from server.ai_model import AIModel
from server.app_manager import AppManager, MatHudFlask
from server.conversation.history_cleanup import IMAGES_SENT_AGAIN_NOTE
from server.conversation.transcript import chat_record_of
from server.openai_api_base import OpenAIAPIBase
from server.providers.local.local_agent_api import LocalAgentAPI
from server.workspace_chat import build_restored_history

IMAGE = "data:image/png;base64,AAAA"
IMAGE_PART = {"type": "image_url", "image_url": {"url": IMAGE}}


def _call(name: str) -> Dict[str, Any]:
    return {"id": f"id_{name}", "type": "function", "function": {"name": name, "arguments": "{}"}}


class TestChatRecord(unittest.TestCase):
    def _texts(self, *messages: Dict[str, Any]) -> List[str]:
        return [record["text"] for record in chat_record_of(messages)["messages"]]

    def test_system_prompt_and_canvas_are_left_out(self) -> None:
        messages = [
            {"role": "developer", "content": "Be brief."},
            {"role": "user", "content": "<canvas>\nPoint A (1, 2)\n</canvas>\n\nWhere is A?"},
            {"role": "assistant", "content": "At (1, 2)."},
        ]
        self.assertEqual(self._texts(*messages), ["Where is A?", "At (1, 2)."])

    def test_json_prompts_give_the_user_message(self) -> None:
        prompt = json.dumps({"user_message": "Draw it", "use_vision": False})
        self.assertEqual(self._texts({"role": "user", "content": prompt}), ["Draw it"])
        self.assertEqual(self._texts({"role": "user", "content": json.dumps({"user_message": None})}), [""])
        self.assertEqual(self._texts({"role": "user", "content": '{"a": 1}'}), ['{"a": 1}'])

    def test_a_tool_round_is_one_reply(self) -> None:
        messages = [
            {"role": "user", "content": "Circle and point"},
            {"role": "assistant", "content": "On it.", "tool_calls": [_call("create_circle")]},
            {"role": "tool", "tool_call_id": "id_create_circle", "content": "ok"},
            {"role": "assistant", "content": None, "tool_calls": [_call("create_point")]},
            {"role": "tool", "tool_call_id": "id_create_point", "content": "ok"},
            {"role": "assistant", "content": "Done."},
        ]
        reply = chat_record_of(messages)["messages"][1]
        self.assertEqual(reply["text"], "On it.\n\nDone.")
        self.assertEqual([tool["name"] for tool in reply["tools"]], ["create_circle", "create_point"])

    def test_the_object_counts_local_models_get_are_left_out(self) -> None:
        text = "Draw it\n[Canvas: 3 Points, 1 Colored_Areas]"
        self.assertEqual(self._texts({"role": "user", "content": text}), ["Draw it"])

    def test_images_are_counted(self) -> None:
        with_text = {"role": "user", "content": [{"type": "text", "text": "What is it?"}, IMAGE_PART]}
        without = {"role": "user", "content": [{"type": "text", "text": "<canvas>\n\n</canvas>"}, IMAGE_PART]}
        first, second = chat_record_of([with_text, without])["messages"]
        self.assertEqual((first["text"], first["images"]), ("What is it?", 1))
        self.assertEqual((second["text"], second["images"]), ("", 1))

    def test_images_sent_again_are_not_counted(self) -> None:
        message = {"role": "user", "content": [{"type": "text", "text": "What is it?"}, IMAGE_PART]}
        record = chat_record_of([message], sent_again=[IMAGE])["messages"][0]
        self.assertEqual(record, {"role": "user", "text": "What is it?"})

    def test_unanswered_message_is_kept_on_request(self) -> None:
        chat = chat_record_of([{"role": "user", "content": "q"}])
        self.assertEqual(build_restored_history(chat), [])
        self.assertEqual(build_restored_history(chat, keep_unanswered=True), [{"role": "user", "content": "q"}])


class TestSwitchingProviders(unittest.TestCase):
    """Through the chat route: a reasoning model of OpenAI, then a local model, then back."""

    def setUp(self) -> None:
        self.enterContext(patch.dict(os.environ, {"REQUIRE_AUTH": "false"}))
        self.app: MatHudFlask = AppManager.create_app()
        self.client = self.app.test_client()
        self.openai = self.app.responses_api
        self.local = LocalAgentAPI(model=AIModel.from_identifier("local-model"))
        self.app.providers["local_agent"] = self.local
        for api in (self.openai, self.local):
            api.client = MagicMock()

    def _send(
        self, text: str, model: str, reply: Optional[str], error: Optional[Exception] = None, **extra: Any
    ) -> List[Dict[str, Any]]:
        """Send a message to the model and return what its API was sent."""
        api: OpenAIAPIBase = self.local if model == "local-model" else self.openai
        create = api.client.chat.completions.create if api is self.local else api.client.responses.create
        if reply is None:
            create.side_effect = error or RuntimeError("no funds")
        elif api is self.local:
            delta = SimpleNamespace(content=reply, tool_calls=None)
            create.return_value = iter([SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason="stop")])])
        else:
            create.side_effect = None
            create.return_value = iter([SimpleNamespace(type="response.output_text.delta", delta=reply)])
        with patch("server.ai_model.AIModel.from_identifier", side_effect=self._model):
            message = {"user_message": text, "ai_model": model, "canvas_state": {}, **extra}
            self.client.post("/send_message_stream", json={"message": json.dumps(message)}).get_data()
        sent: List[Dict[str, Any]] = create.call_args.kwargs["messages" if api is self.local else "input"]
        return [message for message in sent if message["role"] != "system"]

    _real_model = staticmethod(AIModel.from_identifier)

    def _model(self, identifier: str) -> AIModel:
        model = self._real_model(identifier)
        if identifier == "local-model":
            model.provider = "local_agent"
        return model

    def test_the_conversation_follows_the_user(self) -> None:
        self._send("My name is Ada", "gpt-6-sol", "Hello Ada.")
        sent = self._send("What is my name?", "local-model", "Ada.")

        self.assertEqual([m["content"] for m in sent[:2]], ["My name is Ada", "Hello Ada."])
        self.assertTrue(sent[2]["content"].endswith("What is my name?"))

        sent = self._send("Thanks", "gpt-6-sol", "Sure.")
        self.assertEqual([m["content"] for m in sent[:4]], ["My name is Ada", "Hello Ada.", "What is my name?", "Ada."])

    def test_a_message_the_first_model_could_not_answer_goes_along(self) -> None:
        self._send("Draw a circle", "gpt-6-sol", None)
        sent = self._send("Try again", "local-model", "Done.")

        self.assertEqual(len(sent), 1)  # both user messages, merged into one turn
        self.assertTrue(sent[0]["content"].startswith("Draw a circle"))
        self.assertTrue(sent[0]["content"].endswith("Try again"))

    def test_a_stopped_reply_goes_along(self) -> None:
        self._send("Count to ten", "gpt-6-sol", None)
        turn = self.openai.conversation.turn_token
        self.client.post("/save_partial_response", json={"partial_message": "1, 2", "turn": turn})
        sent = self._send("Go on", "local-model", "3")
        self.assertEqual([m["content"] for m in sent[:2]], ["Count to ten", "1, 2"])

    def test_a_switch_during_a_tool_round_names_the_tools(self) -> None:
        self._send("Draw a circle", "gpt-6-sol", None)
        self.openai.store_reply("", [{"id": "c1", "function": {"name": "create_circle", "arguments": "{}"}}])
        sent = self._send("And a point", "local-model", "Done.")
        self.assertEqual([m["content"] for m in sent[:2]], ["Draw a circle", "(Used tools: create_circle.)"])

    def test_attached_images_go_along_to_a_model_with_vision(self) -> None:
        """Through a local model, which gets text only, and back."""
        self._send("Do task 1", "gpt-6-sol", "Done.", attached_images=[IMAGE])
        sent = self._send("Do task 2", "local-model", "I see no image.")
        self.assertIn("(1 attached image was not kept in this conversation.)", sent[0]["content"])
        self.assertNotIn(IMAGE, json.dumps(sent))

        sent = self._send("Do task 2", "gpt-6-sol", "Done.")
        self.assertEqual(sent[-1]["content"][-1], {"type": "input_image", "image_url": IMAGE})
        self.assertEqual(sent[-1]["content"][1], {"type": "input_text", "text": IMAGES_SENT_AGAIN_NOTE})
        sent = self._send("Do task 3", "gpt-6-sol", "Done.")
        self.assertEqual(json.dumps(sent).count(IMAGE), 1)
        self.assertNotIn(IMAGE, json.dumps(sent[-1]))
        sent = self._send("This one", "gpt-6-sol", "Done.", attached_images=["data:image/png;base64,BBBB"])
        self.assertNotIn(IMAGES_SENT_AGAIN_NOTE, json.dumps(sent))

    def test_images_sent_again_that_the_new_model_rejects_do_not_block_the_chat(self) -> None:
        self._send("Do task 1", "gpt-6-sol", "Done.", attached_images=[IMAGE])
        self._send("Do task 2", "local-model", "I see no image.")
        response = httpx2.Response(400, request=httpx2.Request("POST", "http://mock/v1"))
        rejected = openai.BadRequestError("image too large", response=response, body=None)
        self.assertIn(IMAGE, json.dumps(self._send("Do task 2", "gpt-6-sol", None, error=rejected)))
        self.assertNotIn(IMAGE, json.dumps(self._send("Draw a circle", "gpt-6-sol", "Done.")))

    def test_a_new_conversation_hands_over_nothing(self) -> None:
        self._send("My name is Ada", "gpt-6-sol", "Hello Ada.")
        self.client.post("/new_conversation")
        self.assertEqual(len(self._send("Hi", "local-model", "Hello.")), 1)

    def test_the_other_models_running_request_is_abandoned(self) -> None:
        self._send("One", "gpt-6-sol", "1")
        generation = self.openai.conversation.generation
        self._send("Two", "local-model", "2")
        self.assertTrue(self.openai.conversation.is_abandoned(generation))


if __name__ == "__main__":
    unittest.main()
