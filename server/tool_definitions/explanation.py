"""The tool that explains something step by step over the canvas, without changing it."""

from __future__ import annotations

from typing import Any, Dict, List

_DESCRIPTION = (
    "Explains why something in the drawing is true, step by step, in an extra layer over the canvas that never changes "
    "the drawing: each step fades what does not matter, adds marks (arrows, angles, lengths, tinted areas, labels) and "
    "says a sentence. Use it only when the user asks to be shown or walked through something ('show me why', 'walk me "
    "through it', 'explain it on the canvas', 'show me this step by step'). Answer a plain 'why' or 'explain' in words "
    "instead: the user has a Show me button. Never create objects in order to explain; use marks. "
    "Give 3 to 5 steps that lead from what is given to the result, each with one idea that follows from the steps before; "
    "use well-known facts without proving them. Point at what a step talks about with focus and marks, and name only "
    "objects that are on the canvas. The app measures and writes the numbers of length and angle marks itself. "
    "The canvas needs a drawing first; when something must be drawn, draw it and call this last. "
    "Write in the language of the conversation. Afterwards reply with one short sentence only: the steps are in the "
    "chat already, so do not list or repeat them. Example of a step for a circle with diameter AB, center O and a point C "
    "on it: {say: 'OA and OC are both radii, so the triangle AOC has two equal angles.', formula: null, focus: ['O', 'A', "
    "'C'], hide: null, marks: [{type: 'length', at: ['O', 'A'], text: 'r', color: 'green'}, {type: 'length', at: ['O', "
    "'C'], text: 'r', color: 'green'}, {type: 'angle', at: ['O', 'A', 'C'], text: 'α', color: 'orange'}, {type: 'angle', "
    "at: ['A', 'C', 'O'], text: 'α', color: 'orange'}]}"
)

_MARK: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "type": {
            "type": "string",
            "enum": ["highlight", "arrow", "label", "line", "area", "length", "angle"],
            "description": (
                "highlight: a thick outline of objects, a ring around a place. arrow: points at one place, or goes "
                "from the first to the second. label: text at a place, beside what is drawn there. line: a dashed "
                "helper line between two places. area: a tinted polygon over three or more places. length: the "
                "segment between two places with its measured length. angle: the angle at the middle one of three "
                "places with its measured size, drawn as a square corner at 90°"
            ),
        },
        "at": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Places: a point's name such as C, or coordinates in numbers such as (2, 3). For highlight also the "
                "names of other objects (segments, circles, functions, ...)"
            ),
        },
        "text": {
            "type": ["string", "null"],
            "description": (
                "Short text at the mark, plain characters such as α, r or x², no LaTeX. For length and angle only a "
                "name: the app adds the measured value, unless the text ends in ?, which keeps the answer open"
            ),
        },
        "color": {
            "type": ["string", "null"],
            "enum": ["blue", "orange", "green", "red", "purple", "grey", None],
            "description": "The same color for things that belong together or are equal; null is blue",
        },
    },
    "required": ["type", "at", "text", "color"],
    "additionalProperties": False,
}

_STEP: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "say": {
            "type": "string",
            "description": "One or two short sentences, at most 160 characters, plain text without LaTeX or markdown",
        },
        "formula": {
            "type": ["string", "null"],
            "description": "A formula in LaTeX shown large under the sentence, without dollar signs, or null",
        },
        "focus": {
            "type": ["array", "null"],
            "items": {"type": "string"},
            "description": (
                "Names of the objects that stay bright while the others fade, as on the canvas (AB, ABC, f, C); "
                "objects with a mark stay bright anyway. Null keeps everything bright"
            ),
        },
        "hide": {
            "type": ["array", "null"],
            "items": {"type": "string"},
            "description": "Names of objects left out in this step because they are in the way, or null",
        },
        "marks": {
            "type": ["array", "null"],
            "items": _MARK,
            "description": "What is drawn on top in this step only, at most 8 marks, or null",
        },
    },
    "required": ["say", "formula", "focus", "hide", "marks"],
    "additionalProperties": False,
}

EXPLANATION_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "show_explanation",
            "description": _DESCRIPTION,
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "What is explained, such as 'Why the angle at C is 90°'; at most 80 characters",
                    },
                    "steps": {
                        "type": "array",
                        "items": _STEP,
                        "description": "3 to 5 steps in order; up to 8 only when the user wants more detail",
                    },
                },
                "required": ["title", "steps"],
                "additionalProperties": False,
            },
        },
    },
]
