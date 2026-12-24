"""One provider's conversation with the model: the message history and the turn it is in."""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Optional

from server.conversation.history_cleanup import (
    MessageContent,
    MessageDict,
    has_images,
    remove_answered_images,
    remove_canvas_states,
    remove_images_carried_along,
    remove_images_of_earlier_turns,
    without_images,
)
from server.workspace_chat import HistoryTurn

_logger = logging.getLogger("mathud")

TOOL_RESULT_PLACEHOLDER = "Awaiting result..."
# Replaces the placeholders a turn leaves when it ends before its tool results were sent
# (stopped, timed out, or ended at its request limit), so no call is left waiting.
TOOL_RESULT_NOT_RETURNED = "No result: the turn ended before this result was returned."

_SYSTEM_ROLES = ("developer", "system")


class Conversation:
    """The history a provider sends to its model, and the turn its requests belong to.

    A turn is a user message with every request and tool round that answers it. The
    ``generation`` goes up when the conversation is replaced (new, restored), when a
    new turn starts and when the user stops or times out a turn. A request remembers
    the generation it started under; once that is no longer current, its late reply
    is dropped: it never reaches the history, runs no tool calls and streams nothing
    (see ``abandon_requests_in_flight``).
    """

    # Guards "is this reply still current?" plus the history update that follows, against a
    # stop or reset landing in between. One lock for every provider: requests are rare and short.
    lock = threading.RLock()

    def __init__(self, owner: str, system_message: Optional[MessageDict] = None) -> None:
        """``owner`` names the provider in log lines; ``system_message`` leads the history, if there is one."""
        self._owner = owner
        self._instance_id = uuid.uuid4().hex[:12]
        self._generation = 0
        # True once the current generation was ended by a stop, a timeout or a reset and no
        # new user turn has started since: tool results sent without a turn id are dropped then.
        self._turn_ended = False
        self.messages: List[MessageDict] = _leading(system_message)
        # Last canvas state shown to the model, so tool results can report what changed.
        self.last_canvas_state: Optional[Dict[str, Any]] = None
        # The images (data URLs) the user attached last. They stay in the history, so follow-up
        # messages can ask about them, until others are attached or a new conversation starts.
        self.attached_images: List[str] = []

    # --- Turns ---

    @property
    def generation(self) -> int:
        """The generation a request starting now belongs to."""
        return self._generation

    @property
    def turn_token(self) -> str:
        """Identifies this provider's current turn: ``<instance id>:<generation>``.

        The client gets it with every reply and sends it back when it stops or
        times out the turn, so a stop that arrives after the next turn started
        cannot abandon that next turn (see ``abandon_turn``). It also sends it with
        the turn's tool results, which are dropped once the turn is no longer
        current (see ``continue_turn``).
        """
        return self.turn_token_of(self._generation)

    def turn_token_of(self, generation: int) -> str:
        """The turn token of ``generation`` in this conversation."""
        return f"{self._instance_id}:{generation}"

    def begin_turn(self) -> int:
        """A new user message starts a new turn: whatever is still running for an earlier one is abandoned.

        Returns the new turn's generation, which the request runs under.
        """
        with self.lock:
            self.abandon_requests_in_flight()
            remove_images_of_earlier_turns(self.messages, self.attached_images)
            self._turn_ended = False
            return self._generation

    def continue_turn(self, turn_token: Optional[str]) -> Optional[int]:
        """The generation a tool-results request of turn ``turn_token`` runs under; None when that turn ended.

        The client sends the turn it got from the server with every tool-results
        request. A stop, a timeout, a new turn or a new conversation processed
        before that request arrived has ended the turn: the request is dropped,
        so the stopped turn's next reply never lands after the partial message.
        A request without a turn (an older client) continues the current turn
        unless that turn was stopped or the conversation reset since.
        """
        with self.lock:
            if turn_token is None:
                return None if self._turn_ended else self._generation
            return self._generation if turn_token == self.turn_token else None

    def abandon_turn(self, turn_token: str, partial_message: str) -> bool:
        """Abandon the turn ``turn_token`` (stop or client timeout), keeping its partial text.

        Returns False, changing nothing, when that turn is no longer the current
        one: a stop that arrives after the next message was sent must neither drop
        the new turn nor add the old turn's text after the new message.
        """
        with self.lock:
            if turn_token != self.turn_token:
                return False
            self.add_partial_reply(partial_message)
            return True

    def add_partial_reply(self, content: str) -> None:
        """Add the text of a reply the user interrupted.

        The client sends it when the user stops a turn, so the request still running
        for that turn is abandoned: its reply must not land in the history later.
        """
        with self.lock:
            self.abandon_requests_in_flight()
            if content and content.strip():
                self.messages.append({"role": "assistant", "content": content})

    def abandon_requests_in_flight(self) -> None:
        """Drop the late replies of every request started so far (conversation reset, new turn, stop).

        The browser's stop only aborts its fetch: the request goes on here, and a
        reply that ends in tool calls would otherwise append those calls and their
        "Awaiting result..." placeholders to whatever conversation is current then.
        Tools ``search_tools`` loaded stay loaded until the conversation is reset.
        """
        with self.lock:
            self._generation += 1
            self._turn_ended = True
            self._close_unanswered_tool_calls()

    def _close_unanswered_tool_calls(self) -> None:
        """Answer the tool calls still awaiting a result: the turn that made them has ended.

        Their results never reach the model (the follow-up request is dropped, or was
        never sent because the turn hit its request limit), so no call is left with
        the "Awaiting result..." placeholder.
        """
        for message in self.pending_tool_messages():
            if message.get("content") == TOOL_RESULT_PLACEHOLDER:
                message["content"] = TOOL_RESULT_NOT_RETURNED

    # --- Requests ---

    def start_request(self, generation: Optional[int], prepare: Callable[[], None]) -> Optional[int]:
        """Run ``prepare`` (add the prompt to the history) for a request of ``generation``.

        ``generation`` is the one the route claimed for the request (None: the
        current one), so the route and the provider agree on it even when a stop
        lands between them. Returns it, or None, without preparing anything, when
        that generation was abandoned already. Providers call this eagerly, before
        their stream is iterated, so a stop that follows the route's turn event
        always finds the prompt in the history.
        """
        with self.lock:
            if generation is None:
                generation = self._generation
            if self.drops_reply(generation):
                return None
            prepare()
            return generation

    def is_abandoned(self, generation: int) -> bool:
        """True when a request started under ``generation`` was abandoned since."""
        return generation != self._generation

    def drops_reply(self, generation: int) -> bool:
        """True (and logged) when the reply of a request started under ``generation`` must be dropped."""
        if not self.is_abandoned(generation):
            return False
        _logger.info(
            "[%s] Dropped the reply of a request whose turn was stopped or whose conversation was reset",
            self._owner,
        )
        return True

    @contextmanager
    def reply_guard(self, generation: int) -> Iterator[bool]:
        """Yield whether the reply of a request started under ``generation`` may update the history.

        Held across the check and the update, so a stop or reset cannot land in between.
        """
        with self.lock:
            yield not self.drops_reply(generation)

    def messages_for_request(self, with_images: bool = True) -> List[MessageDict]:
        """The history as sent to the model: consecutive user messages are merged into one.

        ``with_images`` is False for a model that takes no images.

        A turn stopped before any text leaves its user message without a reply, so
        the next one follows it directly. Several chat templates (Gemma, Mistral)
        and APIs require user and assistant turns to alternate; the history itself
        keeps both messages as they were sent.
        """
        merged: List[MessageDict] = []
        for message in self.messages if with_images else without_images(self.messages):
            previous = merged[-1] if merged else None
            if previous is not None and _is_plain_user_message(previous) and _is_plain_user_message(message):
                merged[-1] = {**previous, "content": _join_user_contents(previous["content"], message["content"])}
            else:
                merged.append(message)
        return merged

    # --- History ---

    def reset(self, system_message: Optional[MessageDict] = None) -> None:
        """Start a new conversation, led by ``system_message`` if there is one."""
        with self.lock:
            self.abandon_requests_in_flight()
            self.messages = _leading(system_message)
            self.last_canvas_state = None
            self.attached_images = []

    def add_turns(self, history: Sequence[HistoryTurn]) -> None:
        """Append restored plain-text turns as given."""
        for turn in history:
            self.messages.append({"role": turn["role"], "content": turn["content"]})

    def attach_images(self, images: Sequence[str]) -> None:
        """Remember the images of the user message being added; they replace the ones attached before."""
        self.attached_images = list(images)
        remove_images_of_earlier_turns(self.messages, self.attached_images)

    def drop_images_carried_along(self) -> None:
        """The provider rejected a request: send on only the images its user message brought itself.

        A model may not take an image an earlier one took (its size or format), and every
        later message would carry it again and fail as well.
        """
        if has_images(self.messages, self.attached_images):
            remove_images_carried_along(self.messages)
            self.forget_removed_images()

    def forget_removed_images(self) -> None:
        """Forget the attached images when the message that held them left the history."""
        if not has_images(self.messages, self.attached_images):
            self.attached_images = []

    def add_user_message(self, content: MessageContent) -> None:
        self.messages.append({"role": "user", "content": content})

    def add_reply(self, message: MessageDict) -> None:
        """Append the model's reply, a placeholder per tool call it makes, and clean up the history."""
        self.messages.append(message)
        self.add_tool_placeholders(call.get("id") for call in message.get("tool_calls") or [])
        self.clean_up()

    def add_tool_placeholders(self, tool_call_ids: Iterable[Optional[str]]) -> None:
        """Append a tool message awaiting its result for each call."""
        for tool_call_id in tool_call_ids:
            self.messages.append({"role": "tool", "tool_call_id": tool_call_id, "content": TOOL_RESULT_PLACEHOLDER})

    def clean_up(self) -> None:
        """Remove the canvas states and images the model no longer needs."""
        _logger.debug(f"All messages BEFORE removing canvas_state: \n{self.messages}\n\n")
        remove_canvas_states(self.messages)
        remove_answered_images(self.messages, self.attached_images)

    def pending_tool_messages(self) -> List[MessageDict]:
        """The trailing run of tool messages answering the latest tool calls."""
        pending: List[MessageDict] = []
        for message in reversed(self.messages):
            if message.get("role") != "tool":
                break
            pending.append(message)
        pending.reverse()
        return pending

    def leading_system_message(self) -> Optional[MessageDict]:
        """The system prompt's message; None for a provider that keeps it out of the history."""
        if self.messages and self.messages[0].get("role") in _SYSTEM_ROLES:
            return self.messages[0]
        return None


def _leading(system_message: Optional[MessageDict]) -> List[MessageDict]:
    return [] if system_message is None else [system_message]


def _is_plain_user_message(message: MessageDict) -> bool:
    """A user message with text or content parts (not a tool result)."""
    return message.get("role") == "user" and isinstance(message.get("content"), (str, list))


def _join_user_contents(first: MessageContent, second: MessageContent) -> MessageContent:
    """The content of two consecutive user messages as one message."""
    if isinstance(first, str) and isinstance(second, str):
        return f"{first}\n\n{second}"

    def parts(content: MessageContent) -> List[Dict[str, Any]]:
        return [{"type": "text", "text": content}] if isinstance(content, str) else list(content)

    return parts(first) + parts(second)
