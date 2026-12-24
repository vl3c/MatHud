"""What a provider's reply stream may send besides text: activity beats and the message of a failure."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from typing import Any, Callable, Dict, Optional

import httpx2
from openai import APIError, APITimeoutError

_logger = logging.getLogger("mathud")

StreamEvent = Dict[str, Any]

PROVIDER_TIMEOUT_MESSAGE = (
    "The AI provider timed out before responding. Please try again or switch to a different model."
)
PROVIDER_KEY_REJECTED_MESSAGE = (
    "The AI provider rejected the API key. Check the key in the .env file and restart the app, "
    "or switch to a model of another provider."
)


class ProviderReportedError(RuntimeError):
    """A failure the provider reported inside a stream that opened normally; its text is shown to the user.

    ``code`` is the provider's name for the failure, if it gave one, such as "image_too_large".
    """

    def __init__(self, text: str, code: Optional[str] = None) -> None:
        super().__init__(text)
        self.code = code


def provider_error_text(exc: BaseException) -> str:
    """The error with the body of the provider's answer, which names the rejected parameter and the code.

    Since openai 3.76 the text of an SDK error holds only the message.
    """
    body = getattr(exc, "body", None)
    return f"{exc} {body}" if body else str(exc)


def stream_error_user_message(exc: BaseException, default: str) -> str:
    """Return the user-facing message for a streaming failure.

    The OpenAI SDK reports timeouts as APITimeoutError. Older SDK versions let a
    stall after streaming had begun escape as a raw transport TimeoutException,
    so httpx2.TimeoutException is still matched as a fallback. The Anthropic SDK
    has an APITimeoutError of its own, raised from the transport's exception.
    """
    timeouts = (APITimeoutError, httpx2.TimeoutException)
    if isinstance(exc, timeouts) or isinstance(exc.__cause__, timeouts):
        return PROVIDER_TIMEOUT_MESSAGE
    if getattr(exc, "status_code", None) == 401:  # AuthenticationError of the OpenAI and the Anthropic SDK
        return PROVIDER_KEY_REJECTED_MESSAGE
    # The SDK raises APIError itself (not a subclass) for an error sent inside a stream
    if isinstance(exc, ProviderReportedError) or type(exc) is APIError:
        return f"The AI provider reported an error: {exc}"
    return default


class StreamHeartbeat:
    """Tells the client that the model is generating output it is not shown.

    The client ends a turn when a stream stays silent for a minute. Reasoning and tool
    call arguments can take longer and are not streamed as text, so providers send
    ``{"type": "activity"}`` events for them, at most one per ``INTERVAL_SECONDS``. While the model
    writes a call to a tool the event names it, and the first one for a tool is sent at once.
    """

    INTERVAL_SECONDS = 5.0

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._last_beat: Optional[float] = None
        self._last_tool = ""

    def text_sent(self) -> None:
        """Text puts the client back on its short timeout, so the next beat must not be held back."""
        self._last_beat = None

    def beat(self, force: bool = False, tool: str = "") -> Iterator[StreamEvent]:
        """Yield an activity event, or nothing if the last one was sent a moment ago (unless ``force``)."""
        now = self._clock()
        force = force or (bool(tool) and tool != self._last_tool)
        if not force and self._last_beat is not None and now - self._last_beat < self.INTERVAL_SECONDS:
            return
        self._last_beat = now
        self._last_tool = tool
        yield {"type": "activity", "tool": tool} if tool else {"type": "activity"}


def close_stream(stream: Any) -> None:
    """Release the HTTP response of a stream, so the model stops generating when it is abandoned before its end."""
    close = getattr(stream, "close", None)
    if callable(close):
        try:
            close()
        except Exception as exc:
            _logger.debug(f"Closing the stream failed: {exc}")
