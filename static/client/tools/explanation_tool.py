"""The tool ``show_explanation``: checks an explanation against the drawing and opens it over the canvas.

- The whole explanation is checked before anything opens, and a refusal names every problem at once.
- It opens at the end of its batch of tool calls: constructed points may settle only after the last move.
  So it has to be the last thing a batch does to the drawing.
- A turn has no limit on requests, so after two refusals the model is told to answer in words.

The mode and the chat are connected once the page has them (``main.py``). No browser imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, List, Optional

from explanation.drawing_check import measured_values, problems_with
from explanation.explanation import Explanation, read_explanation
from explanation.scene_copy import drawn_objects
from tools.tool_kinds import DRAWING_VALUE_TOOLS, UNDOABLE_TOOLS, VIEW_TOOLS

if TYPE_CHECKING:
    from explanation.explanation_mode import ExplanationMode
    from view.canvas import Canvas

TOOL_NAME = "show_explanation"
_REFUSALS_BEFORE_WORDS = 2
_IN_WORDS = (
    "Do not call show_explanation again for this message: answer in words, and say that it could not be shown "
    "on the canvas."
)
_REPLY = (
    "Now end with one short sentence, such as 'You can step through it on the canvas.' The user reads the steps there "
    "and finds them in the chat as well, so do not list, repeat or sum them up. Only if a measured value contradicts a "
    "step, say so."
)
_OTHER_CHANGING_TOOLS = ("undo", "redo", "load_workspace", "set_parameter", "animate_parameter")
_CHANGING_TOOLS = frozenset((*UNDOABLE_TOOLS, *DRAWING_VALUE_TOOLS, *_OTHER_CHANGING_TOOLS)) - {*VIEW_TOOLS}


class ShownExplanation:
    """An explanation that was opened, and what it needs to be shown once more.

    Attributes:
        explanation: What was shown
    """

    def __init__(self, explanation: Explanation, canvas: "Canvas") -> None:
        self.explanation = explanation
        self._canvas = canvas
        self._drawing = canvas.undo_redo_manager.drawing_signature()

    def is_out_of_date(self) -> bool:
        """Whether the drawing is no longer the one that was explained, slider values included."""
        return bool(self._drawing is None or self._drawing != self._canvas.undo_redo_manager.drawing_signature())


class ExplanationTool:
    """Handles the calls of one chat.

    Attributes:
        is_shown_in_turn: Whether an explanation opened since the user's latest message
    """

    def __init__(self, canvas: "Canvas") -> None:
        self._canvas = canvas
        self._mode: Optional["ExplanationMode"] = None
        self._on_shown: Callable[[ShownExplanation], None] = lambda _shown: None
        self._refusals = 0
        self.is_shown_in_turn = False
        self._names: Optional[List[str]] = None  # the tools of the batch that runs, None between batches
        self._calls = 0  # to this tool in the batch, up to now
        self._pending: Optional[Explanation] = None

    def connect(self, mode: "ExplanationMode", on_shown: Callable[[ShownExplanation], None]) -> None:
        """Give it what opens an explanation, and what is told of each one that opened."""
        self._mode = mode
        self._on_shown = on_shown

    @property
    def mode(self) -> Optional["ExplanationMode"]:
        return self._mode

    def can_show_something(self) -> bool:
        """Whether there is a drawing that could be explained on this page."""
        return self._mode is not None and self._mode.is_supported and bool(self._drawables())

    def begin_turn(self) -> None:
        """A new message of the user: refusals count from here."""
        self._refusals = 0
        self.is_shown_in_turn = False

    def begin_batch(self, tool_calls: Any) -> None:
        self._pending = None
        self._calls = 0
        self._names = [str(call.get("function_name", "")) for call in tool_calls if isinstance(call, dict)]

    def end_batch(self) -> None:
        """Open what the batch has asked for, now that the drawing is at rest."""
        self._names = None
        explanation, self._pending = self._pending, None
        if explanation is not None:
            self._open(explanation)

    def show_explanation(self, title: Any = None, steps: Any = None) -> str:
        """The tool: check the explanation, and have it opened.

        Raises:
            ValueError: It cannot be shown; the text says all that is wrong
        """
        self._calls += 1
        if self._pending is not None:
            raise ValueError(
                "one explanation opens already with these calls, and this one was left out; go on without it"
            )
        problems = self._obstacles()
        if not problems:
            explanation, problems = read_explanation(title, steps)
            problems += problems_with(explanation, self._drawables(), self._unseen_names())
        if problems:
            raise ValueError(self._refusal(problems))
        result = self._describe(explanation)
        if self._names is None:
            self._open(explanation)
        else:
            self._pending = explanation
        return result

    def _obstacles(self) -> List[str]:
        """Why nothing can be explained now, whatever the steps say."""
        if self._mode is None or not self._mode.is_supported:
            return ["explanations on the canvas do not work in this browser"]
        if not self._drawables():
            return ["the canvas is empty; draw what is to be explained first"]
        changing = [name for name in self._later_tools() if name in _CHANGING_TOOLS]
        if changing:
            return [f"{changing[0]} comes after it and changes the canvas; draw first and explain last"]
        return []

    def _later_tools(self) -> List[str]:
        """The tools that the batch calls after the present call to this one."""
        names = self._names or []
        own = [index for index, name in enumerate(names) if name == TOOL_NAME]
        return names[own[self._calls - 1] + 1 :] if 0 < self._calls <= len(own) else []

    def _refusal(self, problems: List[str]) -> str:
        self._refusals += 1
        text = "the explanation was not opened: " + "; ".join(problems) + "."
        if self._refusals >= _REFUSALS_BEFORE_WORDS:
            return f"{text} {_IN_WORDS}"
        return f"{text} Correct all of it in one new call."

    def _describe(self, explanation: Explanation) -> str:
        """What the model needs to know of what the user sees."""
        count = len(explanation.steps)
        text = f"The explanation opens over the canvas with {count} step{'s' if count != 1 else ''}."
        measured = measured_values(explanation, self._drawables())
        if measured:
            text += f" Measured in this drawing: {'; '.join(measured)}."
        return f"{text} {_REPLY}"

    def _open(self, explanation: Explanation) -> None:
        if self._mode is not None:
            self._mode.open(explanation)
            self.is_shown_in_turn = True
            self._on_shown(ShownExplanation(explanation, self._canvas))

    def _unseen_names(self) -> List[str]:
        """Sliders and datasets: the model reads their names, but there is nothing of them on the canvas."""
        everything = self._canvas.drawable_manager.drawables.get_all()
        return [drawable.name for drawable in everything if drawable.get_class_name() in ("Parameter", "Dataset")]

    def _drawables(self) -> List[Any]:
        return list(drawn_objects(self._canvas.drawable_manager))
