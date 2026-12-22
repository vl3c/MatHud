"""The reasoning effort local models are asked for."""

from __future__ import annotations

import logging
import os
from typing import Optional

_logger = logging.getLogger("mathud")

# Reasoning effort sent to the server as the chat-template variable ``reasoning_effort``
# (``chat_template_kwargs``). Without it a reasoning model uses its template's default,
# which can mean thinking until the token limit on a trivial question. "default" omits
# the field for templates or servers that do not want it. There is no "none": omitting
# the field does not turn reasoning off.
REASONING_EFFORT_ENV = "MATHUD_LOCAL_REASONING_EFFORT"
REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max")
DEFAULT_REASONING_EFFORT = "medium"
_OMIT_REASONING_EFFORT = ("default",)
# Values MATHUD_LOCAL_REASONING_EFFORT accepts (the benchmark and scenario CLIs offer these).
REASONING_EFFORT_CHOICES = REASONING_EFFORTS + _OMIT_REASONING_EFFORT


def get_configured_reasoning_effort() -> Optional[str]:
    """Return the effort from MATHUD_LOCAL_REASONING_EFFORT (default "medium"), or None to send none."""
    raw = os.getenv(REASONING_EFFORT_ENV, "").strip().lower()
    if not raw:
        return DEFAULT_REASONING_EFFORT
    if raw in _OMIT_REASONING_EFFORT:
        return None
    if raw in REASONING_EFFORTS:
        return raw
    _logger.warning("Unknown %s value %r; using %r", REASONING_EFFORT_ENV, raw, DEFAULT_REASONING_EFFORT)
    return DEFAULT_REASONING_EFFORT
