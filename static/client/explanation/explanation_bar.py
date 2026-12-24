"""The bar over the bottom of the stage: the sentence of the step, and the buttons.

The texts of all steps lie on top of each other and only the current one is visible, so the bar is as
high as its longest step needs and the view does not shift from step to step. It takes at most a third
of the canvas; a longer text scrolls.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, List, Optional

from browser import html, window

from explanation.explanation import Explanation, Step

if TYPE_CHECKING:
    from explanation.explanation_mode import ExplanationMode

# Between the bar and the edges of the stage, as in the stylesheet
_MARGIN = 10
# The bar's own: scrolling its text or pressing a button must not move the view
_STOPPED_EVENTS = ("pointerdown", "pointermove", "pointerup", "wheel", "click", "dblclick")


class ExplanationBar:
    """Shows one step's words, and steps through, switches off and closes the mode.

    Attributes:
        element: The bar, inside the stage
    """

    def __init__(
        self,
        explanation: Explanation,
        mode: "ExplanationMode",
        parent: Any,
        on_new_height: Callable[[], None],
        typeset: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        """
        Args:
            explanation: What is explained
            mode: What the buttons act on
            parent: The element of the stage
            on_new_height: Called when formulas, typeset a little later, have made the bar higher
            typeset: Shows the LaTeX in an element, and returns a promise; MathJax by default
        """
        self._mode = mode
        self._on_new_height = on_new_height
        self._count = len(explanation.steps)
        self.element = html.DIV(Class="explanation-bar")
        self.element.setAttribute("role", "region")
        self.element.setAttribute("aria-label", explanation.title)
        for event in _STOPPED_EVENTS:
            self.element.bind(event, _stop_event)
        self._texts = [_step_text(step) for step in explanation.steps]
        self._scroller = html.DIV(self._texts, Class="explanation-texts")
        self._scroller.setAttribute("aria-live", "polite")
        self._dots = [self._create_dot(index) for index in range(self._count)]
        self._back = _button("‹", "Back", "Back (left arrow)", mode.back)
        self._next = _button("›", "Next", "Next (right arrow)", mode.next, "explanation-next")
        self.element <= self._scroller
        self.element <= html.DIV(self._controls(), Class="explanation-controls")
        parent <= self.element
        self._height = self.inset()
        if any(step.formula for step in explanation.steps):
            self._typeset(typeset or window.MatHudMathSafety.typesetAndSanitize)

    def inset(self) -> float:
        """How many pixels at the bottom of the stage the bar covers."""
        return float(self.element.offsetHeight) + 2 * _MARGIN

    def show_step(self, index: int) -> None:
        for position, text in enumerate(self._texts):
            text.style.visibility = "inherit" if position == index else "hidden"
        for position, dot in enumerate(self._dots):
            dot.setAttribute("aria-current", "step" if position == index else "false")
        # Not the attribute "disabled", which would throw the keyboard focus out of the bar
        self._back.setAttribute("aria-disabled", "true" if index == 0 else "false")
        self._next.setAttribute("aria-disabled", "true" if index == self._count - 1 else "false")
        self._scroller.scrollTop = 0

    def remove(self) -> None:
        mathjax = getattr(window, "MathJax", None)
        if mathjax and hasattr(mathjax, "typesetClear"):
            mathjax.typesetClear([self._scroller])  # or MathJax keeps its formulas for good
        self.element.remove()

    def take_focus(self) -> None:
        self._next.focus()

    def _controls(self) -> List[Any]:
        return [
            html.DIV([self._back, self._next], Class="explanation-group"),
            html.DIV(self._dots, Class="explanation-group explanation-dots"),
            html.DIV(
                [
                    _button("◱", "Original", "Back to the canvas (Esc); the explanation stays ready", self._switch_off),
                    _button("×", "Close", "Close the explanation", self._close),
                ],
                Class="explanation-group explanation-ways-out",
            ),
        ]

    def _switch_off(self) -> None:
        self._mode.switch_off()

    def _close(self) -> None:
        self._mode.close()

    def _create_dot(self, index: int) -> Any:
        label = f"Step {index + 1} of {self._count}"
        dot = html.BUTTON(type="button", title=label, Class="explanation-dot")
        dot.setAttribute("aria-label", label)
        dot.bind("click", lambda _event: self._mode.go_to(index))
        return dot

    def _typeset(self, typeset: Callable[[Any], Any]) -> None:
        def check_height(_result: Any = None) -> None:
            if self.inset() != self._height:
                self._height = self.inset()
                self._on_new_height()

        typeset(self._scroller).then(check_height)


class SwitchOnButton:
    """What stays over the canvas while the explanation is switched off: the way back to it."""

    def __init__(self, mode: "ExplanationMode", parent: Any, on_press: Callable[[], None]) -> None:
        self._mode = mode
        self.element = html.BUTTON(type="button", title="Show the explanation again", Class="explanation-switch-on")
        self.element.bind("click", lambda _event: on_press())
        parent <= self.element
        self.update()

    def update(self) -> None:
        """Show it only while the explanation is switched off, with the step it would come back to."""
        player = self._mode.player
        is_shown = player is not None and not player.is_on
        self.element.style.display = "" if is_shown else "none"
        if player is not None:
            self.element.text = f"Explanation, step {player.index + 1} of {player.count}"

    def remove(self) -> None:
        self.element.remove()


def _step_text(step: Step) -> Any:
    text = html.DIV(Class="explanation-text")
    sentence = html.P(Class="explanation-say")
    sentence.text = step.say
    text <= sentence
    if step.formula:
        formula = html.DIV(Class="explanation-formula")
        formula.text = f"$${step.formula}$$"
        text <= formula
    return text


def _button(icon: str, word: str, title: str, on_press: Callable[[], None], extra_class: str = "") -> Any:
    """A button whose word gives way to the icon on a narrow canvas."""
    button = html.BUTTON(type="button", title=title, Class=f"explanation-button {extra_class}".strip())
    button.setAttribute("aria-label", word)
    button <= html.SPAN(icon, Class="explanation-icon")
    button <= html.SPAN(word, Class="explanation-word")
    button.bind("click", lambda _event: on_press())
    return button


def _stop_event(event: Any) -> None:
    event.stopPropagation()
