"""The user message a prompt becomes: the canvas block, the user's text and any images."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from server.canvas_state_formatter import render_state
from server.conversation.canvas_prompt_telemetry import is_telemetry_enabled, log_canvas_prompt_telemetry
from server.conversation.canvas_settings import CanvasSettings
from server.conversation.conversation import Conversation
from server.conversation.history_cleanup import MessageContent, has_images, strip_canvas_blocks, strip_view_notes
from server.conversation.json_canvas_prompt import summarize_canvas_state
from server.conversation.prompt_json import parse_prompt_json, without_measurement_keys

# Every format but json puts the canvas in front of the user's text inside these markers.
CANVAS_BLOCK_START = "<canvas>"
CANVAS_BLOCK_END = "</canvas>"

# The only form the browser sends the vision snapshot in (the routes reject anything else).
CANVAS_SNAPSHOT_DATA_URL_PREFIX = "data:image/png;base64,"

# Ends the text of a message that carries earlier attached images again: the history the model
# gets has lost them (the user switched to a model of another provider).
IMAGES_SENT_AGAIN_NOTE = "(The images the user attached earlier in this conversation are included again here.)"


class UserMessageBuilder:
    """Turns the browser's prompt JSON into the content of a user message.

    Building a message also removes the canvas of earlier ones from the history, so
    only the newest state stays in the conversation, and remembers that state: the
    next tool batch is measured against it.
    """

    def __init__(self, conversation: Conversation, canvas_settings: CanvasSettings) -> None:
        self._conversation = conversation
        self._canvas_settings = canvas_settings

    def build(self, full_prompt: str) -> MessageContent:
        """The user message's content: text, or text and image parts.

        Attached images are sent whether or not the vision toggle (canvas snapshot) is on.
        """
        if self._canvas_settings.format == "json":
            return self._build_json_message(full_prompt)
        return self._build_canvas_block_message(full_prompt)

    def _build_canvas_block_message(self, full_prompt: str) -> MessageContent:
        """The <canvas> block plus the user's text, with images when requested."""
        start_time = time.perf_counter()
        prompt_json = parse_prompt_json(full_prompt)
        if prompt_json is None:
            return full_prompt

        text = self.build_text(prompt_json)
        images = images_of_prompt(prompt_json)
        content = self._with_images(text, images, prompt_json) or text
        self._log_telemetry(
            start_time,
            full_prompt=full_prompt,
            normalized_prompt=text,
            content=content,
            has_images=isinstance(content, list),
        )
        return content

    def build_text(self, prompt_json: Dict[str, Any]) -> str:
        """The user's text preceded by the rendered canvas block, if the prompt has a state."""
        user_message = prompt_json.get("user_message")
        text = str(user_message) if user_message is not None else ""
        canvas_state = prompt_json.get("canvas_state")
        if not isinstance(canvas_state, dict):
            return text
        strip_canvas_blocks(self._conversation.messages, keep_latest=False)
        self._record_canvas(canvas_state)
        rendered = render_state(canvas_state, self._canvas_settings.format, self._canvas_settings.budget_tokens)
        block = f"{CANVAS_BLOCK_START}\n{rendered}\n{CANVAS_BLOCK_END}"
        return f"{block}\n\n{text}" if text else block

    def _build_json_message(self, full_prompt: str) -> MessageContent:
        """The prompt JSON itself, or the user's text with its images when there are some."""
        start_time = time.perf_counter()
        self.record_json_canvas(full_prompt)
        normalized_prompt, summary_metrics = summarize_canvas_state(without_measurement_keys(full_prompt))
        prompt_json = parse_prompt_json(normalized_prompt)
        images = images_of_prompt(prompt_json) if prompt_json is not None else []
        user_message = str(prompt_json.get("user_message", "")) if prompt_json is not None else ""
        content = (
            self._with_images(user_message, images, prompt_json) if prompt_json is not None else None
        ) or normalized_prompt
        self._log_telemetry(
            start_time,
            full_prompt=full_prompt,
            normalized_prompt=normalized_prompt,
            normalized_prompt_json=prompt_json,
            content=content,
            has_images=isinstance(content, list),
            summary_metrics=summary_metrics,
        )
        return content

    def _with_images(self, text: str, images: List[str], prompt_json: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
        """Content parts for the text and its images, or None without any.

        The attached images are remembered for the user's next messages. Those attached
        earlier are sent again when the history has lost them.
        """
        attached = [image for image in _attached_images(prompt_json) if _is_image_data_url(image)]
        earlier = self._conversation.attached_images
        if attached:
            self._conversation.attach_images(attached)
        elif earlier and not has_images(self._conversation.messages, earlier):
            text = f"{text}\n\n{IMAGES_SENT_AGAIN_NOTE}" if text else IMAGES_SENT_AGAIN_NOTE
            images = [*images, *earlier]
        return with_images(text, images)

    def record_json_canvas(self, full_prompt: str) -> None:
        """json format: remember the prompt's canvas_state (see ``_record_canvas``)."""
        prompt_json = parse_prompt_json(full_prompt)
        canvas_state = prompt_json.get("canvas_state") if prompt_json is not None else None
        if isinstance(canvas_state, dict):
            self._record_canvas(canvas_state)

    def _record_canvas(self, canvas_state: Dict[str, Any]) -> None:
        """Remember the canvas sent with a user message; the next tool batch is measured against it.

        User messages never carry a view note: the user's view, and anything the user loaded
        or drew, is the user's business. Notes older than the previous turn leave the history.
        """
        strip_view_notes(self._conversation.messages)
        self._conversation.last_canvas_state = canvas_state

    def _log_telemetry(
        self,
        start_time: float,
        *,
        full_prompt: str,
        normalized_prompt: str,
        content: MessageContent,
        has_images: bool,
        normalized_prompt_json: Optional[Dict[str, Any]] = None,
        summary_metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not is_telemetry_enabled():
            return
        log_canvas_prompt_telemetry(
            canvas_format=self._canvas_settings.format,
            full_prompt=full_prompt,
            normalized_prompt=normalized_prompt,
            normalized_prompt_json=normalized_prompt_json,
            output_content=content,
            elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
            summary_metrics=summary_metrics,
            prompt_kind="multimodal" if has_images else "text",
        )


def images_of_prompt(prompt_json: Dict[str, Any]) -> List[str]:
    """The images to send with a prompt: the canvas snapshot when vision is on, then the attached ones."""
    snapshot = _canvas_snapshot(prompt_json)
    return [*([snapshot] if snapshot else []), *_attached_images(prompt_json)]


def _attached_images(prompt_json: Dict[str, Any]) -> List[str]:
    attached = prompt_json.get("attached_images")
    return [image for image in attached if isinstance(image, str)] if isinstance(attached, list) else []


def _is_image_data_url(image: str) -> bool:
    return image.startswith("data:image")


def _canvas_snapshot(prompt_json: Dict[str, Any]) -> Optional[str]:
    """The browser-captured canvas image (a base64 PNG data URL) when vision is on, else None."""
    if not prompt_json.get("use_vision"):
        return None
    snapshot = prompt_json.get("canvas_snapshot")
    if isinstance(snapshot, str) and snapshot.startswith(CANVAS_SNAPSHOT_DATA_URL_PREFIX):
        return snapshot
    return None


def with_images(text: str, images: List[str]) -> Optional[List[Dict[str, Any]]]:
    """Content parts for the text and the images that are data URLs, or None without any such image."""
    parts: List[Dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": image}} for image in images if _is_image_data_url(image)
    ]
    return [{"type": "text", "text": text}, *parts] if parts else None
