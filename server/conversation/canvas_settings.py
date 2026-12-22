"""How the canvas reaches the model: its format and token budget, from the environment or a provider's defaults."""

from __future__ import annotations

import logging
import os
from typing import Optional

from server.canvas_state_formatter import CanvasFormat, parse_canvas_format

_logger = logging.getLogger("mathud")

# Environment variables selecting how canvas state reaches the model (see
# server/canvas_state_formatter.py): "text" (one object per line with computed
# facts), "min_json" (noise-stripped JSON) or "json" (the raw prompt JSON, the
# original behaviour), plus an optional token budget for the canvas block.
CANVAS_FORMAT_ENV = "MATHUD_CANVAS_FORMAT"
CANVAS_BUDGET_ENV = "MATHUD_CANVAS_BUDGET_TOKENS"

# get_current_canvas_state results get this multiple of the canvas budget: the model
# asked for the state, but a huge scene must still not flood the context.
TOOL_RESULT_BUDGET_MULTIPLIER = 2


class CanvasSettings:
    """The canvas format and budget of one provider; both are read from the environment on every use."""

    def __init__(self, default_format: CanvasFormat, default_budget_tokens: Optional[int]) -> None:
        self._default_format = default_format
        self._default_budget_tokens = default_budget_tokens

    @property
    def format(self) -> CanvasFormat:
        """The canvas format from MATHUD_CANVAS_FORMAT, else the provider's default."""
        raw = os.getenv(CANVAS_FORMAT_ENV, "").strip()
        if not raw:
            return self._default_format
        canvas_format = parse_canvas_format(raw)
        if canvas_format is None:
            _logger.warning("Unknown %s value %r; using %r", CANVAS_FORMAT_ENV, raw, self._default_format)
            return self._default_format
        return canvas_format

    @property
    def budget_tokens(self) -> Optional[int]:
        """The canvas token budget from MATHUD_CANVAS_BUDGET_TOKENS (0 = unlimited), else the default."""
        raw = os.getenv(CANVAS_BUDGET_ENV, "").strip()
        if not raw:
            return self._default_budget_tokens
        try:
            budget = int(raw)
        except ValueError:
            _logger.warning("Invalid %s value %r; using %r", CANVAS_BUDGET_ENV, raw, self._default_budget_tokens)
            return self._default_budget_tokens
        return budget if budget > 0 else None

    @property
    def tool_result_budget_tokens(self) -> Optional[int]:
        """The token budget of a canvas state the model asked for with a tool."""
        budget = self.budget_tokens
        return None if budget is None else budget * TOOL_RESULT_BUDGET_MULTIPLIER
