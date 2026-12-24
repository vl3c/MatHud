"""The messages of a provider's conversation as a plain chat record, like one saved with a workspace."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Dict, List

from server.conversation.history_cleanup import MessageDict, image_url_of, without_canvas_block
from server.conversation.prompt_json import parse_prompt_json
from server.workspace_chat import ChatMessageRecord, ChatRecord, ChatToolEntry

# What local models get after the user's text in the json canvas format (see plain_text_message.py).
_TRAILING_OBJECT_COUNTS = re.compile(r"\n\[Canvas: \d+ \w+(?:, \d+ \w+)*\]\Z")


def chat_record_of(messages: Sequence[MessageDict], sent_again: Sequence[str] = ()) -> ChatRecord:
    """What the user and the model said, without canvas states, images and tool results.

    Images are counted, except those (data URLs) that will be ``sent_again``.

    Replies that follow each other with only tool results in between are one message.
    """
    records: List[ChatMessageRecord] = []
    for message in messages:
        if message.get("role") == "user":
            records.append(_user_record(message.get("content"), sent_again))
        elif message.get("role") == "assistant":
            _add_reply(records, message)
    return {"messages": records, "truncated": 0}


def _user_record(content: Any, sent_again: Sequence[str]) -> ChatMessageRecord:
    parts = [part for part in content if isinstance(part, dict)] if isinstance(content, list) else []
    texts = [part.get("text") for part in parts if part.get("type") == "text"] if parts else [content]
    text = _typed_text(texts[0]) if texts and isinstance(texts[0], str) else ""
    record: ChatMessageRecord = {"role": "user", "text": text}
    images = sum(part.get("type") == "image_url" and image_url_of(part) not in sent_again for part in parts)
    if images:
        record["images"] = images
    return record


def _typed_text(text: str) -> str:
    """The user's own words: without the canvas block, or out of the prompt JSON (json canvas format)."""
    prompt = parse_prompt_json(text)
    if prompt is not None and "user_message" in prompt:
        return str(prompt["user_message"] or "")
    return _TRAILING_OBJECT_COUNTS.sub("", without_canvas_block(text))


def _add_reply(records: List[ChatMessageRecord], message: MessageDict) -> None:
    if not records or records[-1]["role"] != "assistant":
        records.append({"role": "assistant", "text": "", "tools": []})
    record = records[-1]
    record["text"] = "\n\n".join(text for text in (record["text"], message.get("content")) if text)
    record["tools"].extend(_tool_entry(call) for call in message.get("tool_calls") or [])


def _tool_entry(call: Dict[str, Any]) -> ChatToolEntry:
    function = call.get("function") or {}
    return {"name": str(function.get("name") or ""), "args": str(function.get("arguments") or ""), "error": False}
