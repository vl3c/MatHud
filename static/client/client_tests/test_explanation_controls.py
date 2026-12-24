"""The bar of an explanation, its keys, moving and zooming the stage, and the marks of a step on it."""

from __future__ import annotations

from typing import Any, List

from browser import document, html, window

from explanation.explanation import Explanation, Mark, Step, read_explanation
from explanation.explanation_mode import OUT_OF_DATE_NOTICE
from explanation.measured_text import angle_text, length_text
from explanation.places import Place
from .test_explanation_mode import SCENES, SIZE, _ExplanationTestCase

_TRIANGLE = {"vertices": [{"x": -4, "y": -2}, {"x": 5, "y": -2}, {"x": 1, "y": 5}], "name": "ABC"}
_LONG = "This step needs many more words than the others do. " * 4


class _ControlsCase(_ExplanationTestCase):
    """An open explanation of a triangle with three steps."""

    def setUp(self) -> None:
        super().setUp()
        self.run_tools([("create_polygon", _TRIANGLE)])
        self.told: List[str] = []
        self.mode.tell = self.told.append
        steps = (Step("First, <b>this</b>."), Step(_LONG, focus=("ABC",)), Step("At last."))
        self.mode.open(Explanation("Why so", steps))

    def index(self) -> int:
        return int(self.mode.player.index)

    def find(self, selector: str) -> Any:
        return self.page.querySelector(selector)

    def press(self, word: str) -> None:
        self.find(f'.explanation-button[aria-label="{word}"]').click()


class TestExplanationBar(_ControlsCase):
    def test_it_shows_the_words_of_the_step_only(self) -> None:
        texts = self.page.querySelectorAll(".explanation-text")
        self.assertEqual(texts[0].textContent, "First, <b>this</b>.", "words are never read as HTML")
        self.assertEqual([text.style.visibility for text in texts], ["inherit", "hidden", "hidden"])
        self.mode.next()
        self.assertEqual([text.style.visibility for text in texts], ["hidden", "inherit", "hidden"])

    def test_buttons_and_dots(self) -> None:
        self.press("Next")
        self.press("Next")
        self.press("Next")
        self.assertEqual(self.index(), 2)
        self.assertEqual(self.find('[aria-label="Next"]').getAttribute("aria-disabled"), "true")
        self.press("Back")
        self.assertEqual(self.index(), 1)
        self.page.querySelectorAll(".explanation-dot")[0].click()
        self.assertEqual(self.index(), 0)
        self.assertEqual(self.find('[aria-current="step"]').getAttribute("aria-label"), "Step 1 of 3")
        self.assertEqual(self.find('[aria-label="Back"]').getAttribute("aria-disabled"), "true")

    def test_it_is_as_high_on_every_step(self) -> None:
        heights = []
        for _ in range(3):
            heights.append(self.find(".explanation-bar").offsetHeight)
            self.mode.next()
        self.assertEqual(len(set(heights)), 1)
        self.assertTrue(heights[0] > 0)

    def test_the_way_back_after_original(self) -> None:
        button = self.find(".explanation-switch-on")
        self.assertEqual(button.style.display, "none")
        self.mode.next()
        self.press("Original")
        self.assertFalse(self.mode.is_on)
        self.assertEqual(button.style.display, "")
        self.assertEqual(button.textContent, "Explanation, step 2 of 3")
        button.click()
        self.assertTrue(self.mode.is_on)
        self.assertEqual((self.index(), button.style.display), (1, "none"))

    def test_the_way_back_to_an_old_drawing_closes_it_and_says_why(self) -> None:
        self.press("Original")
        self.run_tools([("create_point", {"x": 2, "y": 2, "name": "D"})])
        self.run_due_checks()
        self.assertEqual(self.told, [], "nothing is said while it is off")
        self.find(".explanation-switch-on").click()
        self.assertIsNone(self.mode.explanation)
        self.assertEqual(self.told, [OUT_OF_DATE_NOTICE])

    def test_closing_leaves_nothing_behind(self) -> None:
        self.press("Close")
        self.assertIsNone(self.mode.explanation)
        self.assertEqual(self.page.querySelectorAll('[class^="explanation"]').length, 0)
        self.assertEqual(self.told, [])

    def test_a_change_of_the_drawing_is_told(self) -> None:
        self.run_tools([("create_point", {"x": 2, "y": 2, "name": "D"})])
        self.run_due_checks()
        self.assertEqual(len(self.told), 1)
        self.assertIn("because the drawing changed", self.told[0])


class TestExplanationKeys(_ControlsCase):
    def key(self, key: str, target: Any = None, **options: Any) -> bool:
        """Press a key; whether the explanation has used it."""
        event = window.KeyboardEvent.new("keydown", {"key": key, "bubbles": True, "cancelable": True, **options})
        (target if target is not None else self.page).dispatchEvent(event)
        return bool(event.defaultPrevented)

    def test_arrows_step_and_escape_goes_back_to_the_canvas(self) -> None:
        self.assertTrue(self.key("ArrowRight"))
        self.assertTrue(self.key("ArrowRight"))
        self.assertTrue(self.key("ArrowLeft"))
        self.assertEqual(self.index(), 1)
        self.assertTrue(self.key("Escape"))
        self.assertFalse(self.mode.is_on)
        self.assertFalse(self.key("ArrowRight"), "off, the keys belong to the page again")
        self.assertEqual(self.index(), 1)

    def test_other_keys_and_shortcuts_are_left_alone(self) -> None:
        self.assertFalse(self.key("a"))
        self.assertFalse(self.key("ArrowRight", altKey=True))
        self.assertFalse(self.key("ArrowRight", shiftKey=True))
        self.assertEqual(self.index(), 0)

    def test_somebody_who_writes_keeps_the_keys(self) -> None:
        field = html.INPUT()
        self.page <= field
        self.assertFalse(self.key("ArrowRight", field))
        self.assertEqual(self.index(), 0)

    def test_an_empty_chat_box_lets_them_through(self) -> None:
        box = document["chat-input"]
        written = box.value
        try:
            box.value = "why"
            self.assertFalse(self.key("ArrowRight", box))
            box.value = ""
            self.assertTrue(self.key("ArrowRight", box))
        finally:
            box.value = written
        self.assertEqual(self.index(), 1)

    def test_nothing_listens_after_closing(self) -> None:
        self.mode.close()
        self.assertFalse(self.key("Escape"))


class TestExplanationPointer(_ControlsCase):
    def setUp(self) -> None:
        super().setUp()
        self.before = self.everything()

    def view(self) -> Any:
        mapper = self.mode._stage.mapper
        return mapper.scale_factor, mapper.offset.x, mapper.offset.y

    def pointer(self, kind: str, pointer: int, x: float, y: float) -> None:
        rect = self.stage().getBoundingClientRect()
        place = {"clientX": rect.left + x, "clientY": rect.top + y}
        options = {"pointerId": pointer, "button": 0, "bubbles": True, **place}
        self.stage().dispatchEvent(window.PointerEvent.new(f"pointer{kind}", options))

    def test_dragging_moves_the_stage_only(self) -> None:
        scale, x, y = self.view()
        self.pointer("down", 7, 100, 100)
        self.pointer("move", 7, 130, 90)
        self.pointer("up", 7, 130, 90)
        self.pointer("move", 7, 300, 300)
        self.assertEqual(self.view(), (scale, x + 30, y - 10))
        self.mode._pointer._draw()
        self.assert_same(self.before, "after a drag")

    def test_the_wheel_zooms_around_the_pointer(self) -> None:
        mapper = self.mode._stage.mapper
        scale = mapper.scale_factor
        x, y = mapper.screen_to_math(120, 80)
        rect = self.stage().getBoundingClientRect()
        options = {"deltaY": -100, "clientX": rect.left + 120, "clientY": rect.top + 80, "cancelable": True}
        event = window.WheelEvent.new("wheel", options)
        self.stage().dispatchEvent(event)
        self.assertTrue(event.defaultPrevented, "the page must not scroll")
        self.assertGreater(mapper.scale_factor, scale)
        now_x, now_y = mapper.screen_to_math(120, 80)
        self.assertAlmostEqual(now_x, x, places=6)
        self.assertAlmostEqual(now_y, y, places=6)
        self.assert_same(self.before, "after the wheel")

    def test_two_fingers_zoom(self) -> None:
        scale = self.view()[0]
        self.pointer("down", 1, 100, 200)
        self.pointer("down", 2, 200, 200)
        self.pointer("move", 2, 300, 200)
        self.assertAlmostEqual(self.view()[0], scale * 2, places=6)
        self.assert_same(self.before, "after a pinch")

    def test_the_bar_does_not_move_the_view(self) -> None:
        view = self.view()
        bar = self.find(".explanation-bar")
        bar.dispatchEvent(window.PointerEvent.new("pointerdown", {"pointerId": 3, "button": 0, "bubbles": True}))
        bar.dispatchEvent(window.WheelEvent.new("wheel", {"deltaY": -100, "bubbles": True}))
        self.pointer("move", 3, 250, 250)
        self.assertEqual(self.view(), view)


class TestExplanationMarks(_ExplanationTestCase):
    """Marks are drawn in their colors, and only in their own step."""

    def setUp(self) -> None:
        super().setUp()
        self.run_tools([("create_polygon", _TRIANGLE), ("create_circle", {"center_x": 0, "center_y": 0, "radius": 1})])

    def show(self, *marks: Mark) -> None:
        self.mode.open(Explanation("t", (Step("x", focus=("ABC",), marks=marks), Step("y"))))

    def reds(self, which: str) -> int:
        """How many strongly red pixels a layer has."""
        layer = self.layer(which)
        data = layer.getContext("2d").getImageData(0, 0, layer.width, layer.height).data
        count = window.Function.new(
            "d", "let n=0;for(let i=0;i<d.length;i+=4)if(d[i+3]>40&&d[i]>130&&d[i+1]<90&&d[i+2]<90)n++;return n"
        )
        return int(count(data))

    def test_each_type_is_drawn(self) -> None:
        places = {
            "arrow": ("A", "(0, 0)"),
            "label": ("(0, 0)",),
            "line": ("A", "(3, 1.5)"),
            "area": ("A", "B", "(0, 0)"),
            "length": ("A", "B"),
            "angle": ("A", "C", "B"),
            "highlight": ("(2, 2)",),
        }
        for kind, at in places.items():
            text = "here" if kind == "label" else ""
            self.show(Mark(kind, at, text, "red"))
            self.assertGreater(self.reds("marks"), 20, kind)
            self.mode.next()
            self.assertEqual(self.reds("marks"), 0, f"{kind} stays after its step")

    def test_highlights_lie_below_the_marks(self) -> None:
        self.show(Mark("highlight", ("AB",), "", "red"))
        self.assertGreater(self.reds("highlights"), 100)
        self.assertEqual(self.reds("marks"), 0)

    def test_texts_of_measured_marks(self) -> None:
        """The same in the browser as in server_tests/test_explanation_marks.py: its regular expressions differ."""
        places = (Place(0, 0), Place(3, 0))
        for text, shown in (("a", "a = 3"), ("a² = 9", "a² = 9"), ("side 1", "side 1 = 3"), ("a: 3 cm", "a = 3 cm")):
            self.assertEqual(length_text(text, 3.0, *places), shown)
        self.assertEqual(angle_text("∠C 90º", 90.0), "∠C = 90°")
        for text in ("a² = 10", "length 6 cm", "a = -4"):
            self.assertRaises(ValueError, lambda text=text: length_text(text, 3.0, *places))

    def test_powers_are_raised_as_in_python(self) -> None:
        texts = {"x^2.": "x².", "e^-0.5": "e^-0.5", "2^-1.5": "2^-1.5", "x^10": "x¹⁰", "5sqrt(2)": "5√(2)"}
        for say, shown in texts.items():
            explanation, _problems = read_explanation("t", [{"say": say}])
            self.assertEqual(explanation.steps[0].say, shown)

    def test_lists_as_json_text(self) -> None:
        step = '{"say": "x", "marks": [{"type": "line", "at": ["A", {"x": 1, "y": 2.5}]}]}'
        explanation, problems = read_explanation("t", f"[{step}]")
        self.assertEqual(problems, [])
        self.assertEqual(explanation.steps[0].marks[0].at, ("A", "(1, 2.5)"))

    def test_every_plot_gets_an_outline(self) -> None:
        plots = [(tool, {**args, "name": f"plot{i}"}) for i, (tool, args) in enumerate(SCENES["data plots"])]
        self.run_tools(plots)
        for tool, args in plots:
            self.show(Mark("highlight", (args["name"],), "", "red"))
            self.assertGreater(self.reds("highlights"), 100, tool)

    def test_a_mark_out_of_sight_is_brought_into_view(self) -> None:
        self.show(Mark("label", (f"({SIZE}, 0)",), "far away", "red"))
        self.assertGreater(self.reds("marks"), 20)
