"""Tools for parameters and their sliders."""

from __future__ import annotations

from typing import Any, Dict, List

PARAMETER_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "set_parameter",
            "description": "Creates a parameter (a named number with a slider) or changes its value, slider range or step. Parameter names can then be used in function expressions (y = a*x^2 + b, products written explicitly), piecewise pieces, parametric and polar curves, implicit curves and shaded inequalities, create_point / update_point coordinates and the create_circle radius given as text ('a', 'a^2'); those objects follow the parameter when it changes. Create the parameter before drawing with it. Null keeps the current value, range or step; a new parameter defaults to value 1, range -10 to 10, step 0.1. A value outside the min/max given in the same call is refused; a value outside the stored range widens it. Names: letters, digits and _, starting with a letter (a, b2, k_1, ω); not x, y, θ, theta, e, i, pi or a function name (t in a parametric curve is always the curve variable). Returns the value, range, step and the objects that use it.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The parameter name, such as 'a' or 'k'"},
                    "value": {
                        "type": ["number", "null"],
                        "description": "The value (null keeps the current value; 1 for a new parameter, clamped into its range)",
                    },
                    "min": {
                        "type": ["number", "null"],
                        "description": "The slider minimum (null keeps it; -10 for a new parameter)",
                    },
                    "max": {
                        "type": ["number", "null"],
                        "description": "The slider maximum (null keeps it; 10 for a new parameter)",
                    },
                    "step": {
                        "type": ["number", "null"],
                        "description": "The slider step, positive (null keeps it; 0.1 for a new parameter)",
                    },
                },
                "required": ["name", "value", "min", "max", "step"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "animate_parameter",
            "description": "Animates a parameter made with set_parameter: its value moves linearly from start to end over duration_seconds, and everything using it follows (sweep a from 0 to 2*pi). repeat 'once' stops at end, 'loop' starts again from start, 'bounce' goes back and forth; 'stop' stops the animation of the named parameter (or of every parameter when name is null) and keeps the current values. The call returns at once while the animation runs on the canvas; the whole animation is one undo step.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "The parameter to animate (null only with repeat 'stop', to stop every animation)",
                    },
                    "start": {
                        "type": ["number", "null"],
                        "description": "The start value (null: the slider minimum)",
                    },
                    "end": {
                        "type": ["number", "null"],
                        "description": "The end value (null: the slider maximum)",
                    },
                    "duration_seconds": {
                        "type": ["number", "null"],
                        "description": "Seconds from start to end, more than 0 and at most 600 (null: 4)",
                    },
                    "repeat": {
                        "type": ["string", "null"],
                        "enum": ["once", "loop", "bounce", "stop", None],
                        "description": "once (default), loop, bounce, or stop",
                    },
                },
                "required": ["name", "start", "end", "duration_seconds", "repeat"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_parameter",
            "description": "Deletes a parameter (slider). Refused while objects use it; the error names them, so delete or redefine them first.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "The parameter name"}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
]
