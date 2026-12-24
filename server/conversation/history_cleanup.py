"""Taking out of a conversation's messages what the model needs only once: canvas states, images, view notes."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any, Dict, List, Optional, Union

from server.canvas_state_formatter import CHANGES_HEADER
from server.canvas_view_note import VIEW_NOTE_PREFIX

MessageContent = Union[str, List[Dict[str, Any]]]
MessageDict = Dict[str, Any]

# A text part of its own before earlier attached images that a message carries again: the history
# the model gets has lost them (the user switched to a model of another provider).
IMAGES_SENT_AGAIN_NOTE = "(The images the user attached earlier in this conversation are included again here.)"

_LEADING_CANVAS_BLOCK = re.compile(r"\A<canvas>\n.*?\n</canvas>(?:\n\n)?", re.DOTALL)


def remove_canvas_states(messages: Sequence[MessageDict]) -> None:
    """Remove canvas state from the user messages.

    JSON prompts lose their state in every user message. A <canvas> block is
    kept on the latest user message, where tool results report changes
    against it, and is removed from older ones.
    """
    strip_canvas_blocks(messages, keep_latest=True)
    for message in messages:
        if message.get("role") != "user" or "content" not in message:
            continue
        content = message["content"]
        if isinstance(content, str):
            message["content"] = _without_json_canvas_state(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    part["text"] = _without_json_canvas_state(part.get("text", ""))


def _without_json_canvas_state(text: str) -> str:
    """A prompt JSON without its canvas state or summary; any other text is returned unchanged."""
    if "canvas_state" not in text:
        return text
    try:
        prompt_json = json.loads(text)
    except json.JSONDecodeError:
        return text
    if not isinstance(prompt_json, dict):
        return text
    prompt_json.pop("canvas_state", None)
    prompt_json.pop("canvas_state_summary", None)
    return json.dumps(prompt_json)


def strip_canvas_blocks(messages: Sequence[MessageDict], keep_latest: bool) -> None:
    """Remove the leading <canvas> block from user messages (optionally not the latest one)."""
    user_messages = [m for m in messages if m.get("role") == "user"]
    if keep_latest:
        user_messages = user_messages[:-1]
    for message in user_messages:
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = without_canvas_block(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    part["text"] = without_canvas_block(part["text"])


def without_canvas_block(text: str) -> str:
    """A user message's text without the <canvas> block in front of it."""
    return _LEADING_CANVAS_BLOCK.sub("", text, count=1)


def remove_answered_images(messages: Sequence[MessageDict], kept: Sequence[str] = ()) -> None:
    """Remove image content from the user messages the model has finished answering, except the images ``kept``.

    This reduces token usage: every provider resends this history with each request.
    While the current turn still waits for tool results, its own message keeps its
    images, and so do the unanswered messages right before it: the model has not
    finished the request they belong to, and the client sends them only once.
    """
    end = len(messages)
    if messages and messages[-1].get("role") == "tool":
        while end > 0 and messages[end - 1].get("role") != "user":
            end -= 1
        while end > 0 and messages[end - 1].get("role") == "user":
            end -= 1
    _strip_images(messages, end, kept)


def remove_images_of_earlier_turns(messages: Sequence[MessageDict], kept: Sequence[str] = ()) -> None:
    """Remove the images of a turn that was stopped or failed after a tool round, except the images ``kept``.

    Only a finished reply cleans the history. A message the model never answered at all
    keeps its images: it is sent again together with the next one.
    """
    answered = [index for index, message in enumerate(messages) if message.get("role") == "assistant"]
    if answered:
        _strip_images(messages, answered[-1], kept)


def remove_images_carried_along(messages: Sequence[MessageDict]) -> None:
    """Remove the images the latest user message did not bring itself: those of earlier turns and those sent again.

    Messages the model never answered count as part of the latest one.
    """
    start = len(messages)
    while start > 0 and messages[start - 1].get("role") != "user":
        start -= 1
    end = start
    while start > 0 and messages[start - 1].get("role") == "user":
        start -= 1
    _strip_images(messages, start, ())
    sent_again = [message for message in messages[start:end] if _carries_images_again(message)]
    _strip_images(sent_again, len(sent_again), ())


def _carries_images_again(message: MessageDict) -> bool:
    content = message.get("content")
    return isinstance(content, list) and {"type": "text", "text": IMAGES_SENT_AGAIN_NOTE} in content


def _strip_images(messages: Sequence[MessageDict], end: int, kept: Sequence[str]) -> None:
    """Replace the content parts of the user messages before ``end`` by their text.

    The latest message with images of ``kept`` (data URLs) keeps those images.
    """
    holder = _latest_message_with(messages, kept)
    for message in messages[:end]:
        content = message.get("content")
        if message.get("role") != "user" or not isinstance(content, list):
            continue
        text_parts = [part for part in content if isinstance(part, dict) and part.get("type") == "text"]
        if text_parts:
            images = [part for part in content if image_url_of(part) in kept] if message is holder else []
            message["content"] = [*text_parts, *images] if images else text_parts[0].get("text", "")


def _latest_message_with(messages: Sequence[MessageDict], images: Sequence[str]) -> Optional[MessageDict]:
    """The latest user message that holds one of the images."""
    for message in reversed(messages):
        content = message.get("content")
        if message.get("role") == "user" and isinstance(content, list):
            if any(image_url_of(part) in images for part in content):
                return message
    return None


def has_images(messages: Sequence[MessageDict], images: Sequence[str]) -> bool:
    """Whether a user message holds one of the images (data URLs)."""
    return _latest_message_with(messages, images) is not None


def image_url_of(part: Any) -> Optional[str]:
    """The data URL of an image part; None for any other content part."""
    if not isinstance(part, dict) or part.get("type") != "image_url":
        return None
    image = part.get("image_url")
    url = image.get("url") if isinstance(image, dict) else None
    return url if isinstance(url, str) else None


def without_images(messages: Sequence[MessageDict]) -> List[MessageDict]:
    """The messages with their text only, for a model that takes no images; the originals stay as they are."""
    copies = [dict(message) for message in messages]
    _strip_images(copies, len(copies), ())
    return copies


def strip_view_notes(messages: Sequence[MessageDict]) -> None:
    """Remove "View note:" lines older than the previous turn from the tool messages.

    The previous turn keeps its notes: the user's new message may answer one ("yes,
    zoom"), and its suggested view must still be there.
    """
    users = [index for index, message in enumerate(messages) if message.get("role") == "user"]
    previous_turn_start = users[-1] if users else 0
    for message in messages[:previous_turn_start]:
        content = message.get("content")
        if message.get("role") == "tool" and isinstance(content, str):
            message["content"] = _without_view_note_lines(content)


def _without_view_note_lines(text: str) -> str:
    """``text`` without its view note: "View note:" lines (and a [canvas changes] header left with
    nothing under it), and the "view_note" key of a min_json canvas line."""
    if VIEW_NOTE_PREFIX not in text:
        return text
    lines = [_without_view_note_key(line) for line in text.split("\n") if not line.startswith(VIEW_NOTE_PREFIX)]
    if lines and lines[-1] == CHANGES_HEADER:
        lines.pop()
    return "\n".join(lines)


def _without_view_note_key(line: str) -> str:
    """A min_json canvas line (sent as [canvas now]) without its "view_note" key."""
    if not line.startswith("{") or '"view_note"' not in line:
        return line
    try:
        canvas = json.loads(line)
    except json.JSONDecodeError:
        return line
    if not isinstance(canvas, dict):
        return line
    canvas.pop("view_note", None)
    return json.dumps(canvas, separators=(",", ":"), ensure_ascii=False)
