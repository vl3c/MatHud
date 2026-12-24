"""Explanations in the chat: the words that stay, Replay, the Show me button and what is said meanwhile."""

from __future__ import annotations

import unittest
from typing import Any, Dict, List

from chat.ai_interface import SHOW_ME_MESSAGE, AIInterface
from explanation.explanation import Explanation, Step
from explanation.explanation_mode import OUT_OF_DATE_NOTICE
from tools.explanation_tool import ExplanationTool
from view.canvas import Canvas
from .test_chat_persistence import _DetachedChatUI

_WORDS: Dict[str, Any] = {"title": "Why <i>so</i>", "steps": ["One.", "Two."]}
_EXPLANATION = Explanation("Why so", (Step("One."), Step("Two.")))


class TestExplanationInTheChat(unittest.TestCase):
    def setUp(self) -> None:
        self.ui = _DetachedChatUI()
        self.pressed: List[str] = []

    def find_all(self, selector: str) -> List[Any]:
        return list(self.ui.history.querySelectorAll(selector))

    def answer(self, text: str) -> None:
        self.ui.on_stream_token(text)
        self.ui.finalize_stream()

    def test_its_words_stand_under_the_answer(self) -> None:
        self.ui.keep_explanation(_WORDS, lambda: self.pressed.append("replay"))
        self.answer("It is on the canvas.")
        (entry,) = self.find_all(".chat-explanation")
        self.assertEqual(entry.querySelector("summary").textContent, "Explanation: Why <i>so</i> (2 steps)")
        self.assertFalse(entry.querySelector("details").open, "folded")
        self.assertEqual([item.textContent for item in entry.querySelectorAll("li")], ["One.", "Two."])
        entry.querySelector("button").click()
        self.assertEqual(self.pressed, ["replay"])
        self.assertEqual(self.ui.transcript.messages[-1]["explanation"], _WORDS)
        self.ui.print_kept_explanation()
        self.ui.reset_streaming_state()
        self.answer("Another answer.")
        self.assertEqual(len(self.find_all(".chat-explanation")), 1, "once")

    def test_without_an_answer_it_gets_a_message_of_its_own(self) -> None:
        self.ui.keep_explanation(_WORDS, lambda: None)
        self.ui.print_kept_explanation()
        self.assertEqual(len(self.find_all(".chat-message .chat-explanation")), 1)
        self.assertEqual(self.ui.transcript.messages, [{"role": "assistant", "text": "", "explanation": _WORDS}])

    def test_in_a_loaded_chat_it_is_only_text(self) -> None:
        self.ui.keep_explanation(_WORDS, lambda: None)
        self.answer("It is on the canvas.")
        saved = self.ui.transcript.to_state()
        loaded = _DetachedChatUI()
        loaded.restore_transcript(saved)
        self.assertEqual(loaded.history.querySelectorAll(".chat-explanation li").length, 2)
        self.assertEqual(loaded.history.querySelectorAll(".chat-explanation button").length, 0)

    def test_show_me_belongs_to_the_latest_answer(self) -> None:
        self.answer("Because of Thales.")
        self.ui.offer_show_me(lambda: self.pressed.append("show me"))
        (button,) = self.find_all(".chat-show-me")
        button.click()
        self.assertEqual(self.pressed, ["show me"])
        self.ui.print_user_message("/zoom in")
        self.assertEqual(len(self.find_all(".chat-show-me")), 1, "a command asks the AI nothing")
        self.ui.print_user_message("thanks", record=True)
        self.assertEqual(self.find_all(".chat-show-me"), [])

    def test_progress_goes_when_the_reply_comes(self) -> None:
        self.ui.show_progress("Preparing…")
        self.ui.show_progress("Preparing…")
        self.assertEqual([line.textContent for line in self.find_all(".chat-progress")], ["Preparing…"])
        self.answer("Here it is.")
        self.assertEqual(self.find_all(".chat-progress"), [])
        self.ui.show_progress("Preparing…")
        self.ui.clear_progress()
        self.assertEqual(len(self.find_all(".chat-message")), 1, "no empty message stays")


class _FakeMode:
    """Stands in for the mode; test_explanation_mode.py has the real one."""

    is_supported = True

    def __init__(self) -> None:
        self.opened: List[Explanation] = []

    def open(self, explanation: Explanation) -> None:
        self.opened.append(explanation)


class TestExplanationAndTheAssistant(unittest.TestCase):
    def setUp(self) -> None:
        self.canvas = Canvas(300, 300, draw_enabled=False)
        self.canvas.drawable_manager.point_manager.create_point(1, 1, "A")
        self.ai = AIInterface.__new__(AIInterface)
        self.ui = _DetachedChatUI()
        self.ai._chat_ui = self.ui
        self.ai.is_processing = True
        self.ai.explanation_tool = ExplanationTool(self.canvas)
        self.mode: Any = _FakeMode()
        self.ai.connect_explanations(self.mode)
        self.sent: List[Any] = []
        self.ai.send_user_message = lambda message, **options: self.sent.append((message, options))

    def show(self) -> None:
        steps = [{"say": step.say, "formula": None, "focus": None, "hide": None, "marks": None} for step in _STEPS]
        self.ai.explanation_tool.show_explanation("Why so", steps)

    def answer(self, text: str) -> None:
        self.ui.on_stream_token(text)
        self.ui.finalize_stream()

    def buttons(self, selector: str) -> List[Any]:
        return list(self.ui.history.querySelectorAll(selector))

    def test_replay_opens_it_again(self) -> None:
        self.show()
        self.answer("There.")
        self.buttons(".chat-explanation button")[0].click()
        self.assertEqual(self.mode.opened, [_EXPLANATION, _EXPLANATION])

    def test_replay_on_a_changed_drawing_says_so_instead(self) -> None:
        self.show()
        self.answer("There.")
        self.canvas.drawable_manager.point_manager.create_point(2, 2, "B")
        self.buttons(".chat-explanation button")[0].click()
        self.assertEqual(len(self.mode.opened), 1)
        self.assertIn(OUT_OF_DATE_NOTICE, self.ui.history.textContent)

    def test_show_me_asks_for_it(self) -> None:
        self.answer("Because.")
        self.ai._offer_show_me()
        self.buttons(".chat-show-me")[0].click()
        self.assertEqual(self.sent, [(SHOW_ME_MESSAGE, {"asks_to_be_shown": True})])

    def test_no_show_me_after_an_explanation_or_on_an_empty_canvas(self) -> None:
        self.show()
        self.answer("There.")
        self.ai._offer_show_me()
        self.assertEqual(self.buttons(".chat-show-me"), [])
        self.ai.explanation_tool.begin_turn()
        self.canvas.clear()
        self.ai._offer_show_me()
        self.assertEqual(self.buttons(".chat-show-me"), [])

    def test_outside_a_turn_its_words_are_printed_at_once(self) -> None:
        self.ai.is_processing = False
        self.show()
        self.assertEqual(len(self.buttons(".chat-explanation")), 1)

    def test_a_failure_to_open_does_not_end_the_turn(self) -> None:
        def fail(_explanation: Explanation) -> None:
            raise ValueError("no stage")

        self.mode.open = fail
        self.ai.explanation_tool.begin_batch([{"function_name": "show_explanation"}])
        self.show()
        self.ai._open_asked_explanation()
        self.assertIn("could not be shown", self.ui.history.textContent)


_STEPS = _EXPLANATION.steps
