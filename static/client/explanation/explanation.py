"""An explanation: a title, and steps that each say something and show what it is about.

``read_explanation`` reads what the model sent and lists everything that is wrong with it at once, so
that one more try can fix it all. Whether the names and places are on this drawing is looked at by
``drawing_check.py``.

No browser imports.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

MAX_STEPS = 8
MAX_MARKS = 8
MAX_TITLE = 80
# The model is told less, because it cannot count characters; a refusal costs the user many seconds
ADVISED_SAY = 160
MAX_SAY = 220
MAX_FORMULA = 200
MAX_MARK_TEXT = 40

# Each type of mark, with the least and the most entries of its ``at``
MARK_PLACES: Dict[str, Tuple[int, Optional[int]]] = {
    "highlight": (1, None),
    "arrow": (1, 2),
    "label": (1, 1),
    "line": (2, 2),
    "area": (3, None),
    "length": (2, 2),
    "angle": (3, 3),
}
# What the entries are, for the message when their number is wrong
_AT_WORDS: Dict[str, str] = {
    "highlight": "the names of one or more objects",
    "arrow": "one place, or two (from, to)",
    "label": "one place",
    "line": "two places",
    "area": "three or more places",
    "length": "two places",
    "angle": "three places, the corner in the middle",
}
# Dark enough to be read on white
MARK_COLORS: Dict[str, str] = {
    "blue": "#1d4ed8",
    "orange": "#c2410c",
    "green": "#15803d",
    "red": "#b91c1c",
    "purple": "#7e22ce",
    "grey": "#4b5563",
}
DEFAULT_COLOR = "blue"

# \frac, \(, $x^2$, $a = b$; "$5" is money
_LATEX = re.compile(r"\\[A-Za-z(\[]|\$[^$]*[\\^_{}][^$]*\$|\$[A-Za-z(][^$]*\$")
# What is left of x^{n} once x^{2} is written as x²
_BRACES = re.compile(r"[\^_]\{")
# What models write in plain text for x² and √. A decimal exponent is matched to be left alone: a
# lookahead behind the digits lets it through in Brython
_POWER = re.compile(r"\^(?:\(([-−]?\d+)\)|\{([-−]?\d+)\}|([-−]?\d+)(\.\d+)?)")
_ROOT = re.compile(r"(?<![A-Za-z])sqrt(?=\()")
_RAISED = str.maketrans("0123456789-−", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁻")
# The axes and the grid are no objects: they are always there, faded with the rest
_AXES = re.compile(r"(?:[xy][-_ ]?ax[ie]s|ax[ie]s|grid)$", re.IGNORECASE)
_FORMULA_SIGNS = (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$"))


@dataclass(frozen=True)
class Mark:
    """Something drawn on top of the copy, for one step.

    Attributes:
        kind: One of ``MARK_PLACES``
        at: Places: names of points, or coordinates "(2, 3)"; for a highlight also names of other objects
        text: What is written at it, "" for nothing
        color: One of ``MARK_COLORS``
    """

    kind: str
    at: Tuple[str, ...]
    text: str = ""
    color: str = DEFAULT_COLOR


@dataclass(frozen=True)
class Step:
    """One step.

    Attributes:
        say: The sentence in the bar
        formula: LaTeX shown below it, "" for none
        focus: Names of the objects that stay bright; None for all of them
        hide: Names of the objects left out in this step
        marks: What is drawn on top
    """

    say: str = ""
    formula: str = ""
    focus: Optional[Tuple[str, ...]] = None
    hide: Tuple[str, ...] = ()
    marks: Tuple[Mark, ...] = ()


@dataclass(frozen=True)
class Explanation:
    title: str
    steps: Tuple[Step, ...]


def read_explanation(title: Any, steps: Any) -> Tuple[Explanation, List[str]]:
    """The explanation the model sent, as far as it can be read, and all that is wrong with it."""
    problems: List[str] = []
    text = _words(title)
    if not text:
        problems.append("title is missing")
    elif len(text) > MAX_TITLE:
        problems.append(f"title has {len(text)} characters; at most {MAX_TITLE}")
    entries = _list(steps)
    if not entries:
        problems.append("steps is empty; give 3 to 5 steps")
    elif len(entries) > MAX_STEPS:
        problems.append(f"there are {len(entries)} steps; at most {MAX_STEPS}, better 3 to 5")
    read = tuple(_read_step(entry, f"step {number}", problems) for number, entry in enumerate(entries, 1))
    return Explanation(text, read), problems


def _read_step(entry: Any, where: str, problems: List[str]) -> Step:
    if not isinstance(entry, dict):
        problems.append(f"{where} is not an object with say, formula, focus, hide and marks")
        return Step()
    say = _words(entry.get("say"))
    if not say:
        problems.append(f"{where}: say is missing")
    elif len(say) > MAX_SAY:
        problems.append(f"{where}: say has {len(say)} characters; at most {ADVISED_SAY}")
    if _LATEX.search(_text(entry.get("say"))) or _BRACES.search(say):
        problems.append(f"{where}: say has LaTeX in it; write plain text such as x² or α, and put LaTeX in formula")
    formula = _bare_formula(_text(entry.get("formula")))
    if len(formula) > MAX_FORMULA:
        problems.append(f"{where}: formula has {len(formula)} characters; at most {MAX_FORMULA}")
    if not _is_balanced(formula):
        problems.append(f"{where}: the braces of formula do not match")
    marks = _list(entry.get("marks"))
    if len(marks) > MAX_MARKS:
        problems.append(f"{where} has {len(marks)} marks; at most {MAX_MARKS}")
    read = [_read_mark(mark, f"{where}, mark {number}", problems) for number, mark in enumerate(marks, 1)]
    return Step(
        say=say,
        formula=formula,
        focus=_objects(entry.get("focus")) or None,
        hide=_objects(entry.get("hide")),
        marks=tuple(mark for mark in read if mark is not None),
    )


def _read_mark(entry: Any, where: str, problems: List[str]) -> Optional[Mark]:
    """A mark, or None for one that cannot be drawn."""
    if not isinstance(entry, dict):
        problems.append(f"{where} is not an object with type, at, text and color")
        return None
    kind = _text(entry.get("type")).lower()
    if kind not in MARK_PLACES:
        problems.append(f"{where}: type '{kind}' is not one of {', '.join(MARK_PLACES)}")
        return None
    at = _names(entry.get("at"))
    if kind == "highlight" and at and not _objects(at):
        return None  # the axes alone
    if kind == "highlight":
        at = _objects(at)
    least, most = MARK_PLACES[kind]
    is_drawable = len(at) >= least and (most is None or len(at) <= most)
    if not is_drawable:
        problems.append(f"{where}: at of a mark of type {kind} takes {_AT_WORDS[kind]}, not {len(at)}")
    text = _words(entry.get("text"))
    if kind == "label" and not text:
        problems.append(f"{where}: a label needs a text")
    if len(text) > MAX_MARK_TEXT:
        problems.append(f"{where}: text has {len(text)} characters; at most {MAX_MARK_TEXT}")
    if _LATEX.search(_text(entry.get("text"))) or _BRACES.search(text):
        problems.append(f"{where}: text has LaTeX in it; write plain text such as α or x²")
    color = _text(entry.get("color")).lower().replace("gray", "grey") or DEFAULT_COLOR
    if color not in MARK_COLORS:
        problems.append(f"{where}: color '{color}' is not one of {', '.join(MARK_COLORS)}")
        color = DEFAULT_COLOR
    return Mark(kind, at, text, color) if is_drawable else None


def _is_null(value: Any) -> bool:
    """Whether nothing was given; some models write the word."""
    return value is None or (isinstance(value, str) and value.strip().lower() in ("", "null", "none"))


def _text(value: Any) -> str:
    if _is_null(value) or value is True or not isinstance(value, (str, int, float)):
        return ""
    return " ".join(str(value).split())


def _words(value: Any) -> str:
    """Text to be read, with powers and roots as people write them."""
    return _ROOT.sub("√", _POWER.sub(_raised, _text(value)))


def _raised(power: Any) -> str:
    if power.group(4):
        return str(power.group(0))
    return str(power.group(1) or power.group(2) or power.group(3)).translate(_RAISED)


def _objects(value: Any) -> Tuple[str, ...]:
    return tuple(name for name in _names(value) if not _AXES.match(name))


def _list(value: Any) -> List[Any]:
    """A list; one entry alone counts as a list of it, and a list may come as JSON text."""
    if _is_null(value):
        return []
    if isinstance(value, str) and value.lstrip()[:1] in ("[", "{"):
        try:
            value = json.loads(value)
        except Exception:  # not JSON; Brython raises more than ValueError
            return [value]
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _names(value: Any) -> Tuple[str, ...]:
    """Names or places. A pair of numbers in a list is a place written as JSON."""
    entries = _list(value)
    if len(entries) == 2 and all(_is_number(entry) for entry in entries):
        entries = [entries]
    names = [_name(entry) for entry in entries]
    return tuple(name for name in names if name)


def _name(entry: Any) -> str:
    """A name, or a place written as [2, 3] or {"x": 2, "y": 3}."""
    if isinstance(entry, dict):
        entry = (entry.get("x"), entry.get("y"))
    if isinstance(entry, (list, tuple)):
        return f"({', '.join(_text(number) for number in entry)})"
    return _text(entry)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_balanced(formula: str) -> bool:
    """Whether every brace has its partner; MathJax shows the source of a formula where one is missing."""
    depth = 0
    for brace in re.findall(r"\\.|[{}]", formula):
        depth += {"{": 1, "}": -1}.get(brace, 0)
        if depth < 0:
            return False
    return depth == 0


def _bare_formula(formula: str) -> str:
    """The formula without the dollar signs or brackets around it, which the bar adds itself."""
    for start, end in _FORMULA_SIGNS:
        if formula.startswith(start) and formula.endswith(end) and len(formula) >= len(start) + len(end):
            return formula[len(start) : len(formula) - len(end)].strip()
    return formula
