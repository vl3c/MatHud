"""show_explanation: what it refuses, when it opens, and the ways it is found and asked for."""

from __future__ import annotations

import json
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest

from server.app_manager import AppManager
from server.routes.message_request import read_message_request
from server.tool_loading import load_tool
from server.tool_search.local_search import search_locally
from server_tests import client_renderer  # noqa: F401  (installs the browser stubs)
from tools.explanation_tool import ExplanationTool, ShownExplanation
from tools.function_registry import FunctionRegistry
from view.canvas import Canvas


class FakeMode:
    """Stands in for the mode, which needs a page."""

    is_supported = True

    def __init__(self) -> None:
        self.opened: List[str] = []

    def open(self, explanation: Any) -> None:
        self.opened.append(explanation.title)


class Chat:
    """A canvas with a tool that is connected, as a chat has them."""

    def __init__(self) -> None:
        self.canvas = Canvas(400, 400, draw_enabled=False)
        self.tools = FunctionRegistry.get_available_functions(self.canvas, MagicMock())
        self.tool = ExplanationTool(self.canvas)
        self.mode = FakeMode()
        self.shown: List[ShownExplanation] = []
        self.tool.connect(self.mode, self.shown.append)

    def draw(self) -> None:
        for name, x, y in (("A", 0, 0), ("B", 4, 0), ("C", 0, 3)):
            self.tools["create_point"](x=x, y=y, name=name)

    def begin_batch(self, *names: str) -> None:
        self.tool.begin_batch([{"function_name": name, "arguments": {}} for name in names])


@pytest.fixture
def chat() -> Chat:
    chat = Chat()
    chat.draw()
    return chat


def steps(focus: str = "A") -> List[Dict[str, Any]]:
    marks = [{"type": "length", "at": ["B", "C"], "text": None, "color": None}]
    return [{"say": "It is so.", "formula": None, "focus": [focus], "hide": None, "marks": marks}]


def refusal(chat: Chat, **args: Any) -> str:
    with pytest.raises(ValueError) as error:
        chat.tool.show_explanation(**{"title": "Why", "steps": steps(), **args})
    return str(error.value)


# ------------------- Opening -------------------


def test_it_opens_at_the_end_of_the_batch(chat: Chat) -> None:
    chat.begin_batch("create_point", "show_explanation")
    result = chat.tool.show_explanation("Why", steps())
    assert "with 1 step." in result and "step 1: length B, C = 5" in result
    assert chat.mode.opened == [] and not chat.tool.is_shown_in_turn
    chat.tool.end_batch()
    assert chat.mode.opened == ["Why"] and chat.tool.is_shown_in_turn
    assert chat.shown[0].explanation.title == "Why"
    chat.begin_batch("undo")
    chat.tool.end_batch()
    assert chat.mode.opened == ["Why"], "only once"


def test_a_shown_explanation_knows_whether_it_still_fits(chat: Chat) -> None:
    chat.tool.show_explanation("Why", steps())
    assert not chat.shown[0].is_out_of_date()
    chat.tools["create_point"](x=1, y=1, name="Z")
    assert chat.shown[0].is_out_of_date()
    chat.tools["undo"]()
    assert not chat.shown[0].is_out_of_date()


def test_a_slider_that_came_to_rest_elsewhere_makes_it_out_of_date(chat: Chat) -> None:
    chat.tools["set_parameter"](name="a", value=1, min=0, max=4, step=None)
    parameters = chat.canvas.drawable_manager.parameter_manager
    parameters.animator = MagicMock(running=True)
    chat.tool.show_explanation("Why", steps())
    parameters.animator.running = False
    assert not chat.shown[0].is_out_of_date()
    chat.tools["translate_object"](name="B", x_offset=1, y_offset=0)
    assert chat.shown[0].is_out_of_date()


# ------------------- Refusals -------------------


def test_a_slider_may_stand_among_the_objects(chat: Chat) -> None:
    chat.tools["set_parameter"](name="a", value=1, min=0, max=4, step=None)
    chat.tool.show_explanation("Why", [{**steps()[0], "focus": ["A", "a"], "hide": ["a"]}])
    assert "nothing in focus" in refusal(chat, steps=steps(focus="a"))


def test_nothing_opens_after_a_refusal(chat: Chat) -> None:
    chat.begin_batch("show_explanation")
    text = refusal(chat, title="", steps=steps(focus="Q"))
    assert "title is missing" in text and "'Q' is not on the canvas" in text
    chat.tool.end_batch()
    assert chat.mode.opened == []


def test_after_two_refusals_the_model_answers_in_words(chat: Chat) -> None:
    assert "Correct all of it in one new call" in refusal(chat, title="")
    assert "answer in words" in refusal(chat, title="")
    chat.tool.begin_turn()
    assert "Correct all of it in one new call" in refusal(chat, title="")


def test_drawing_after_it_in_the_batch_is_refused(chat: Chat) -> None:
    chat.begin_batch("show_explanation", "create_point")
    assert "create_point comes after it" in refusal(chat)
    chat.begin_batch("show_explanation", "set_parameter")
    assert "set_parameter comes after it" in refusal(chat)
    chat.begin_batch("create_point", "show_explanation", "zoom", "evaluate_expression")
    chat.tool.show_explanation("Why", steps())


def test_a_second_one_in_the_batch_is_refused(chat: Chat) -> None:
    chat.begin_batch("show_explanation", "show_explanation")
    chat.tool.show_explanation("Why", steps())
    assert "one explanation opens already" in refusal(chat)
    chat.begin_batch("show_explanation")
    assert "Correct all of it in one new call" in refusal(chat, title=""), "it does not count as a refusal"


def test_an_empty_canvas_is_refused() -> None:
    chat = Chat()
    assert not chat.tool.can_show_something()
    assert "the canvas is empty" in refusal(chat)
    chat.draw()
    assert chat.tool.can_show_something()


def test_a_browser_without_the_layers_is_refused(chat: Chat) -> None:
    chat.mode.is_supported = False
    assert not chat.tool.can_show_something()
    assert "do not work in this browser" in refusal(chat)


# ------------------- Asking for it -------------------


def found(query: str) -> List[str]:
    return [tool["function"]["name"] for tool in search_locally(query, 10).tools]


@pytest.mark.parametrize(
    "query",
    [
        "step-by-step explanation on the canvas",
        "show the user why the angle is 90 degrees",
        "walk me through the proof",
        "explain on the canvas why the tangent is perpendicular",
        "visual proof of the pythagorean theorem",
        "highlight and explain the angles",
        "explain on the graph why f has two roots",
        "show me the proof step by step",
        "prove visually that the triangle is right",
        "take me through the proof",
        "show_explanation",
    ],
)
def test_wording_that_asks_to_be_shown_finds_it_first(query: str) -> None:
    assert found(query)[0] == "show_explanation"


@pytest.mark.parametrize(
    "query",
    [
        "why is the angle 90 degrees",
        "explain why the area is 6",
        "show the tangent and tell me why it is steep",
        "highlight the shortest path and explain the result",
        "draw an arrow from A to B",
        "measure the angle at C",
        "walk me through the graph with a breadth first search",
        "I don't see why the graph is missing, redraw it",
        "explain the graph",
        "label the triangle with its lengths and angles",
        "show me the derivative step by step",
        "color the area under the curve",
    ],
)
def test_other_wording_does_not_find_it(query: str) -> None:
    assert "show_explanation" not in found(query)


@pytest.mark.parametrize(("sent", "is_asked"), [(True, True), (False, False), ("true", False), (None, False)])
def test_the_show_me_button_says_so_in_the_request(sent: Any, is_asked: bool) -> None:
    request = read_message_request({"message": json.dumps({"user_message": "x", "asks_to_be_shown": sent})})
    assert request.asks_to_be_shown is is_asked


def test_the_request_of_the_button_loads_the_tool() -> None:
    app = AppManager.create_app()
    load_tool(app, app.ai_api, "show_explanation")
    load_tool(app, app.ai_api, "show_explanation")
    assert app.ai_api.tool_set.loaded_names() == ["show_explanation"]
    assert app.responses_api.tool_set.loaded_names() == ["show_explanation"]
