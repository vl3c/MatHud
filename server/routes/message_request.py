"""What the two chat routes read from a request, checked."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from server.config import MAX_ATTACHED_IMAGES, MAX_IMAGE_BASE64_BYTES
from server.conversation.user_message import CANVAS_SNAPSHOT_DATA_URL_PREFIX


ATTACHED_IMAGE_DATA_URL_PREFIX = "data:image/"


class InvalidMessageRequest(ValueError):
    """The request cannot be answered; its text is the error message for the client."""


@dataclass
class MessageRequest:
    """One request to the model: a new user message, or the tool results that continue a turn."""

    message: str  # the prompt JSON as sent, which the providers read
    ai_model: Optional[str]
    attached_images: Optional[List[str]]
    tool_call_results: Any
    turn: Any  # the turn token the server gave the client, sent back with tool results
    action_trace: Any
    asks_to_be_shown: bool = False  # sent by a Show me button: the model needs show_explanation

    @property
    def has_tool_results(self) -> bool:
        return isinstance(self.tool_call_results, str) and bool(self.tool_call_results)


def read_message_request(payload: Any) -> MessageRequest:
    """The request in a chat route's JSON body, or InvalidMessageRequest."""
    if not isinstance(payload, dict):
        raise InvalidMessageRequest("Invalid request body")
    message = payload.get("message")
    if not isinstance(message, str) or not message:
        raise InvalidMessageRequest("Message is required")

    prompt = _read_prompt(message)
    ai_model = prompt.get("ai_model")
    images = prompt.get("attached_images")
    attached_images = [image for image in images if isinstance(image, str)] if isinstance(images, list) else None
    check_attached_images(attached_images)
    check_canvas_snapshot(prompt.get("canvas_snapshot"))
    return MessageRequest(
        message=message,
        ai_model=ai_model if isinstance(ai_model, str) else None,
        attached_images=attached_images,
        tool_call_results=prompt.get("tool_call_results"),
        turn=payload.get("turn"),
        action_trace=payload.get("action_trace"),
        asks_to_be_shown=prompt.get("asks_to_be_shown") is True,
    )


def _read_prompt(message: str) -> Dict[str, Any]:
    try:
        prompt = json.loads(message)
    except (json.JSONDecodeError, TypeError):
        prompt = None
    if not isinstance(prompt, dict):
        raise InvalidMessageRequest("Invalid message format")
    return prompt


def check_attached_images(images: Optional[List[str]]) -> None:
    """Attached images must be image data URLs (never an address to fetch) within the count and size limits."""
    if not images:
        return
    if len(images) > MAX_ATTACHED_IMAGES:
        raise InvalidMessageRequest(f"Too many attached images (maximum {MAX_ATTACHED_IMAGES})")
    if not all(image.startswith(ATTACHED_IMAGE_DATA_URL_PREFIX) for image in images):
        raise InvalidMessageRequest("Attached images must be image data URLs")
    if any(len(image) > MAX_IMAGE_BASE64_BYTES for image in images):
        raise InvalidMessageRequest(f"Attached image exceeds the maximum size of {MAX_IMAGE_BASE64_BYTES} bytes")


def check_canvas_snapshot(snapshot: object) -> None:
    """The browser-captured vision snapshot must be a base64 PNG data URL within the per-image size cap."""
    if snapshot is None:
        return
    if not isinstance(snapshot, str) or not snapshot.startswith(CANVAS_SNAPSHOT_DATA_URL_PREFIX):
        raise InvalidMessageRequest("Canvas snapshot must be a base64 PNG data URL")
    if len(snapshot) > MAX_IMAGE_BASE64_BYTES:
        raise InvalidMessageRequest(f"Canvas snapshot exceeds the maximum size of {MAX_IMAGE_BASE64_BYTES} bytes")
