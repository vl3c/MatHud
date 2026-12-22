"""Reading the prompt JSON the browser sends."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from server.canvas_state_formatter import CANVAS_SIZE_KEY, CURVE_EXTENTS_KEY


def parse_prompt_json(full_prompt: str) -> Optional[Dict[str, Any]]:
    """Parse the prompt JSON and return the parsed dict, or None on failure."""
    try:
        prompt_json = json.loads(full_prompt)
    except (json.JSONDecodeError, TypeError):
        return None
    return prompt_json if isinstance(prompt_json, dict) else None


def without_measurement_keys(full_prompt: str) -> str:
    """The prompt JSON without the client's measuring data (canvas size, curve extents) in canvas_state.

    Those keys only feed the view note; the model never sees them. Returns the prompt
    unchanged when it has none of them.
    """
    try:
        prompt_json = json.loads(full_prompt)
    except (json.JSONDecodeError, TypeError):
        return full_prompt
    state = prompt_json.get("canvas_state") if isinstance(prompt_json, dict) else None
    if not isinstance(state, dict) or not (CANVAS_SIZE_KEY in state or CURVE_EXTENTS_KEY in state):
        return full_prompt
    prompt_json["canvas_state"] = {k: v for k, v in state.items() if k not in (CANVAS_SIZE_KEY, CURVE_EXTENTS_KEY)}
    return json.dumps(prompt_json)
