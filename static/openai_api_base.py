"""
MatHud OpenAI API Base Module

Base class for OpenAI API implementations providing shared functionality
for both Chat Completions and Responses APIs.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union

import httpx2
from openai import APIError, APITimeoutError, OpenAI

from static.ai_model import AIModel
from static.env_config import get_api_key
from static.canvas_state_formatter import (
    CANVAS_SIZE_KEY,
    CHANGES_HEADER,
    CURVE_EXTENTS_KEY,
    CanvasFormat,
    parse_canvas_format,
    render_state,
    render_update,
)
from static.canvas_view_note import VIEW_NOTE_PREFIX, view_note
from static.canvas_state_summarizer import compare_canvas_states
from static.functions_definitions import FUNCTIONS, FunctionDefinition
from static.response_metrics import ResponseMetrics, ResponseMetricsTracker
from static.token_estimation import estimate_tokens_from_bytes
from static.workspace_chat import HistoryTurn

# Use the shared MatHud logger for file logging
_logger = logging.getLogger("mathud")

MessageContent = Union[str, List[Dict[str, Any]]]
MessageDict = Dict[str, Any]
StreamEvent = Dict[str, Any]

# Tool mode type
ToolMode = Literal["full", "search"]

TOOL_RESULT_PLACEHOLDER = "Awaiting result..."
# Replaces the placeholders a turn leaves when it ends before its tool results were sent
# (stopped, timed out, or ended at its request limit), so no call is left waiting.
TOOL_RESULT_NOT_RETURNED = "No result: the turn ended before this result was returned."

# Finish reasons whose tool calls the client runs (see AIInterface._should_run_tools).
# Tool calls of any other ending (e.g. partial calls of a "length" reply) are not
# stored, so no placeholder is left waiting for a result that never comes.
TOOL_CALL_FINISH_REASONS = frozenset({"tool_calls", "function_call"})

PROVIDER_TIMEOUT_MESSAGE = (
    "The AI provider timed out before responding. Please try again or switch to a different model."
)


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


class ProviderReportedError(RuntimeError):
    """A failure the provider reported inside a stream that opened normally; its text is shown to the user."""


def stream_error_user_message(exc: BaseException, default: str) -> str:
    """Return the user-facing message for a streaming failure.

    The OpenAI SDK reports timeouts as APITimeoutError. Older SDK versions let a
    stall after streaming had begun escape as a raw transport TimeoutException,
    so httpx2.TimeoutException is still matched as a fallback.
    """
    if isinstance(exc, (APITimeoutError, httpx2.TimeoutException)):
        return PROVIDER_TIMEOUT_MESSAGE
    # The SDK raises APIError itself (not a subclass) for an error sent inside a stream
    if isinstance(exc, ProviderReportedError) or type(exc) is APIError:
        return f"The AI provider reported an error: {exc}"
    return default


class StreamHeartbeat:
    """Tells the client that the model is generating output it is not shown.

    The client ends a turn when a stream stays silent for a minute. Reasoning and tool
    call arguments can take longer and are not streamed as text, so providers send
    ``{"type": "activity"}`` events for them, at most one per ``INTERVAL_SECONDS``.
    """

    INTERVAL_SECONDS = 5.0

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._last_beat: Optional[float] = None

    def text_sent(self) -> None:
        """Text puts the client back on its short timeout, so the next beat must not be held back."""
        self._last_beat = None

    def beat(self, force: bool = False) -> Iterator[StreamEvent]:
        """Yield an activity event, or nothing if the last one was sent a moment ago (unless ``force``)."""
        now = self._clock()
        if not force and self._last_beat is not None and now - self._last_beat < self.INTERVAL_SECONDS:
            return
        self._last_beat = now
        yield {"type": "activity"}


# Environment variable selecting how many tools the model sees up front:
# "search" (default) exposes search_tools plus essentials, "full" exposes every tool.
TOOL_EXPOSURE_ENV = "MATHUD_TOOL_EXPOSURE"


def get_configured_tool_mode() -> ToolMode:
    """Return the tool mode configured by MATHUD_TOOL_EXPOSURE (default: "search")."""
    raw = os.getenv(TOOL_EXPOSURE_ENV, "search").strip().lower()
    if raw == "full":
        return "full"
    if raw != "search":
        _logger.warning("Unknown %s value %r; using 'search'", TOOL_EXPOSURE_ENV, raw)
    return "search"


# Environment variables selecting how canvas state reaches the model (see
# static/canvas_state_formatter.py): "text" (one object per line with computed
# facts), "min_json" (noise-stripped JSON) or "json" (the raw prompt JSON, the
# original behaviour), plus an optional token budget for the canvas block.
CANVAS_FORMAT_ENV = "MATHUD_CANVAS_FORMAT"
CANVAS_BUDGET_ENV = "MATHUD_CANVAS_BUDGET_TOKENS"

# Non-json formats put the canvas in front of the user's text inside these markers.
CANVAS_BLOCK_START = "<canvas>"
CANVAS_BLOCK_END = "</canvas>"
_LEADING_CANVAS_BLOCK = re.compile(r"\A<canvas>\n.*?\n</canvas>(?:\n\n)?", re.DOTALL)

_DEV_MSG_INTRO = "You are an educational graphing calculator AI interface that can draw shapes, perform calculations and help users explore mathematics. Use the provided tools for calculations rather than computing results yourself, so every result shown comes from the math engine. Write expressions in tool arguments in ASCII syntax (for example x^2, pi, sqrt(x), <=), even when the user types symbols such as x², π, √ or ≤."
_DEV_MSG_OUTRO = "Never use emoticons or emoji in your responses. When performing multiple steps, include a succinct summary of all actions taken in your final response. INFO: Point labels and coordinates are hardcoded to be shown next to all points on the canvas."
_CANVAS_PROMPT_SENTENCES: Dict[CanvasFormat, str] = {
    "json": "Canvas state is included with user messages; base your actions on it. For large scenes it may be summarized to reduce noise; when you need complete details, call get_current_canvas_state. Canvas state may be stale after tool calls, so re-check live state between actions when needed.",
    "min_json": "Each user message starts with the current canvas as compact JSON in a <canvas> block, and after tool calls the last tool result ends with the [canvas changes] (one changed object per line).",
    "text": "Each user message starts with the current canvas in a <canvas> block (one object per line as name = definition, followed after tool calls by [canvas changes] at the end of the last tool result); the lengths, areas and angles it lists come from the math engine and can be quoted directly.",
}

# After a tool batch, the [canvas changes] may end with a view note (static/canvas_view_note.py)
# when something the model just drew can't be seen. The app never changes the view on its own,
# and neither should the model: it mentions the problem and offers the suggested view. Notes
# older than the previous turn are removed from the history when the user sends a new message.
VIEW_NOTE_GUIDANCE = "If the [canvas changes] after the tool calls you made since the user's latest message end with a view note (something you just drew is too small or too flat on screen, or outside the visible area), end your reply with one short sentence that mentions it and offers the suggested zoom. Never call zoom or other view tools because of a view note: change the view only when the user asks for it or agrees."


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


def _is_canvas_state_result(value: Any) -> bool:
    """True for a get_current_canvas_state result value: ``{"type": "canvas_state", "value": {...}}``."""
    return isinstance(value, dict) and value.get("type") == "canvas_state" and isinstance(value.get("value"), dict)


def build_developer_message(canvas_format: CanvasFormat) -> str:
    """Return the system prompt describing how canvas state is presented in ``canvas_format``."""
    return f"{_DEV_MSG_INTRO} {_CANVAS_PROMPT_SENTENCES[canvas_format]} {VIEW_NOTE_GUIDANCE} {_DEV_MSG_OUTRO}"


# Essential tool names that should always be available after injection
ESSENTIAL_TOOLS = frozenset(
    {
        "search_tools",
        "undo",
        "redo",
        "get_current_canvas_state",
    }
)


def _build_search_mode_tools() -> List[FunctionDefinition]:
    """Build the minimal tool set for search mode.

    Returns:
        List containing search_tools and essential tools only.
    """
    search_tools: List[FunctionDefinition] = []
    for tool in FUNCTIONS:
        func = tool.get("function", {})
        name = func.get("name", "")
        if name == "search_tools" or name in ESSENTIAL_TOOLS:
            search_tools.append(tool)
    return search_tools


# Precomputed search mode tools
SEARCH_MODE_TOOLS: List[FunctionDefinition] = _build_search_mode_tools()

# Most tools search_tools keeps loaded at once; past it only the latest search's tools stay.
MAX_LOADED_TOOLS = 16


def _tool_name(tool: FunctionDefinition) -> str:
    """The function name of a tool definition ("" when it has none)."""
    return str(tool.get("function", {}).get("name", ""))


class OpenAIAPIBase:
    """Base class for OpenAI API implementations."""

    # Canvas format and canvas-block token budget (None = unlimited) unless
    # MATHUD_CANVAS_FORMAT / MATHUD_CANVAS_BUDGET_TOKENS override them.
    DEFAULT_CANVAS_FORMAT: CanvasFormat = "text"
    DEFAULT_CANVAS_BUDGET_TOKENS: Optional[int] = 4000

    # System prompt for the default canvas format; build_developer_message covers the others.
    DEV_MSG = build_developer_message(DEFAULT_CANVAS_FORMAT)

    # get_current_canvas_state results get this multiple of the canvas budget: the model
    # asked for the state, but a huge scene must still not flood the context.
    TOOL_RESULT_BUDGET_MULTIPLIER = 2

    # Last canvas state shown to the model, so tool results can report what changed.
    _last_canvas_state: Optional[Dict[str, Any]] = None

    # Metrics of the most recent model request (see static/response_metrics.py).
    last_response_metrics: Optional[ResponseMetrics] = None
    # Bumped when the conversation is replaced (new, restored), when a new user turn
    # starts and when the user stops or times out a turn. A request remembers the
    # generation it started under; once that is no longer current, its late reply is
    # dropped: it never reaches the history, runs no tool calls and streams nothing
    # (see ``abandon_requests_in_flight``).
    _conversation_generation: int = 0
    # True once the current generation was ended by a stop, a timeout or a reset and no
    # new user turn has started since: tool results sent without a turn id are dropped then.
    _turn_ended: bool = False
    # Guards "is this reply still current?" plus the history update that follows, against a
    # stop or reset landing in between. One lock for every provider: requests are rare and short.
    _history_lock = threading.RLock()

    SEARCH_MODE_MSG = """Tool loading: at the start only search_tools and a few essential tools (undo, redo, get_current_canvas_state) are available. Before using any other tool, call search_tools with a short description of what you want to do (e.g. "plot a function", "evaluate an expression at a point"); the matching tools are then loaded and stay available for the rest of the conversation, so call a loaded tool directly instead of searching for it again. Calls to tools that were not loaded fail."""

    CANVAS_SUMMARY_MODE_ENV = "AI_CANVAS_SUMMARY_MODE"
    CANVAS_HYBRID_MAX_BYTES_ENV = "AI_CANVAS_HYBRID_FULL_MAX_BYTES"
    CANVAS_SUMMARY_TELEMETRY_ENV = "AI_CANVAS_SUMMARY_TELEMETRY"
    DEFAULT_CANVAS_SUMMARY_MODE = "hybrid"
    DEFAULT_CANVAS_HYBRID_FULL_MAX_BYTES = 6000

    @staticmethod
    def _initialize_api_key() -> str:
        """Initialize the OpenAI API key from environment or .env file.

        Returns a placeholder if the key is not found, allowing the application
        to start with other providers configured. Actual OpenAI API calls will
        fail with an authentication error in that case.
        """
        # required=False: OpenAI is the default provider but the app can start
        # without an OpenAI key when the user configures a third-party provider
        # (Anthropic, OpenRouter).  A missing key degrades gracefully — actual
        # OpenAI API calls will fail with an auth error at call time.
        api_key: str = get_api_key("OPENAI_API_KEY", required=False, fallback="")
        if not api_key:
            logging.getLogger("mathud").warning("OPENAI_API_KEY not found. OpenAI models will be unavailable.")
            return "not-configured"
        return api_key

    def __init__(
        self,
        model: Optional[AIModel] = None,
        temperature: float = 0.2,
        tools: Optional[Sequence[FunctionDefinition]] = None,
        max_tokens: int = 16000,
        tool_mode: ToolMode = "full",
    ) -> None:
        """Initialize OpenAI API client and conversation state.

        Args:
            model: AI model to use. Defaults to the default model.
            temperature: Sampling temperature.
            tools: Custom tool definitions. Defaults to all FUNCTIONS.
            max_tokens: Maximum tokens in response.
            tool_mode: Tool mode - "full" for all tools, "search" for search_tools + essentials.
        """
        self.client = OpenAI(api_key=self._initialize_api_key())
        self.model: AIModel = model if model is not None else AIModel.get_default_model()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._tool_mode: ToolMode = tool_mode
        self._custom_tools: Optional[Sequence[FunctionDefinition]] = tools
        self._injected_tools: bool = False  # Track if tools were dynamically injected
        self._loaded_tools: List[FunctionDefinition] = []  # Tools search_tools loaded, in load order
        self.tools: Sequence[FunctionDefinition] = self._resolve_tools()
        self.messages: List[MessageDict] = [{"role": "developer", "content": self._build_system_prompt()}]

    def _build_system_prompt(self) -> str:
        """Return the system prompt, explaining search-first tool loading when it is active."""
        developer_message = build_developer_message(self._get_canvas_format())
        if self._tool_mode == "search" and self._custom_tools is None:
            return f"{developer_message} {OpenAIAPIBase.SEARCH_MODE_MSG}"
        return developer_message

    def _refresh_system_prompt(self) -> None:
        """Rewrite the leading system/developer message after the tool mode changes."""
        if self.messages and self.messages[0].get("role") in ("developer", "system"):
            self.messages[0]["content"] = self._build_system_prompt()

    def _resolve_tools(self) -> Sequence[FunctionDefinition]:
        """Resolve the active tool set based on mode and custom tools.

        Returns:
            The appropriate tool set for the current configuration.
        """
        if self._custom_tools is not None:
            return list(self._custom_tools)
        if self._tool_mode == "search":
            return SEARCH_MODE_TOOLS
        return list(FUNCTIONS)

    def get_tool_mode(self) -> ToolMode:
        """Get the current tool mode.

        Returns:
            The current tool mode ("full" or "search").
        """
        return self._tool_mode

    def set_tool_mode(self, mode: ToolMode) -> None:
        """Set the tool mode and update available tools.

        Args:
            mode: The tool mode to set ("full" or "search").
        """
        if mode not in ("full", "search"):
            raise ValueError(f"Invalid tool mode: {mode}. Must be 'full' or 'search'.")

        if self._tool_mode != mode:
            self._tool_mode = mode
            # Only update tools if not using custom tools
            if self._custom_tools is None:
                self._injected_tools = False
                self._loaded_tools = []
                self.tools = self._resolve_tools()
                self._refresh_system_prompt()
                msg = f"Tool mode changed to: {mode} ({len(self.tools)} tools available)"
                print(msg)
                _logger.info(msg)

    def inject_tools(self, tools: Sequence[FunctionDefinition], include_essentials: bool = True) -> None:
        """Load tools found by ``search_tools`` for the rest of the conversation.

        Loaded tools accumulate: those already loaded keep their place and new ones
        are appended, so the tool list, which every request sends ahead of the
        history, changes only when a search finds a new tool and the provider's
        prompt cache stays valid across turns. When the new tools would pass
        ``MAX_LOADED_TOOLS``, only they stay loaded: unloading any tool changes the
        list from that tool on, which costs the cache as much as starting over, and
        starting over leaves room for the next searches. ``reset_tools`` (a new
        conversation) unloads all.

        Args:
            tools: List of tool definitions to make available.
            include_essentials: If True, the essential tools (search_tools, undo, redo,
                get_current_canvas_state) lead the list.
        """
        if not tools:
            _logger.debug("inject_tools called with empty tools list, ignoring")
            return

        loaded = self._merge_loaded_tools(self._loaded_tools, tools, include_essentials)
        if len(loaded) > MAX_LOADED_TOOLS:
            loaded = self._merge_loaded_tools([], tools, include_essentials)[:MAX_LOADED_TOOLS]

        changed = not self._injected_tools or [_tool_name(t) for t in loaded] != self.loaded_tool_names()
        self._loaded_tools = loaded
        self._injected_tools = True
        essentials = list(SEARCH_MODE_TOOLS) if include_essentials else []
        self.tools = essentials + loaded
        if changed:
            msg = f"Loaded tools: {len(self.tools)} available (essentials={'included' if include_essentials else 'excluded'})"
            _logger.info(msg)

    @staticmethod
    def _merge_loaded_tools(
        loaded: Sequence[FunctionDefinition], tools: Sequence[FunctionDefinition], include_essentials: bool
    ) -> List[FunctionDefinition]:
        """``loaded`` followed by the tools of ``tools`` not loaded yet (essentials left out when they lead)."""
        merged: List[FunctionDefinition] = list(loaded)
        names = {_tool_name(tool) for tool in merged}
        for tool in tools:
            name = _tool_name(tool)
            if name in names or (include_essentials and name in ESSENTIAL_TOOLS):
                continue
            merged.append(tool)
            names.add(name)
        return merged

    def reset_tools(self) -> None:
        """Reset tools to the default set based on current tool mode.

        Call this after using inject_tools to restore normal tool availability.
        """
        if self._injected_tools:
            self._injected_tools = False
            self._loaded_tools = []
            self.tools = self._resolve_tools()
            msg = f"Tools reset to {self._tool_mode} mode ({len(self.tools)} tools)"
            _logger.info(msg)

    def loaded_tool_names(self) -> List[str]:
        """Names of the tools ``search_tools`` has loaded, in load order."""
        return [_tool_name(tool) for tool in self._loaded_tools]

    def _unload_searched_tools(self) -> None:
        """Unload the tools ``search_tools`` loaded: a new or restored conversation starts from the default tools."""
        if getattr(self, "_injected_tools", False):
            self.reset_tools()

    def has_injected_tools(self) -> bool:
        """Check if tools were dynamically injected.

        Returns:
            True if tools have been injected via inject_tools(), False otherwise.
        """
        return self._injected_tools

    def get_model(self) -> AIModel:
        """Get the current AI model instance."""
        return self.model

    def _start_response_metrics(self, api: str, streamed: bool = True) -> ResponseMetricsTracker:
        """Start measuring one request to the model (see static/response_metrics.py)."""
        return ResponseMetricsTracker(
            provider=str(getattr(self.model, "provider", "") or ""),
            model=str(getattr(self.model, "id", "") or ""),
            api=api,
            streamed=streamed,
        )

    def _finish_response_metrics(
        self,
        tracker: ResponseMetricsTracker,
        finish_reason: Optional[str],
        tool_calls: int,
        error: Optional[str] = None,
    ) -> ResponseMetrics:
        """Close the request's metrics and keep them as ``last_response_metrics``."""
        metrics = tracker.finish(finish_reason, tool_calls, error=error)
        self.last_response_metrics = metrics
        return metrics

    def create_chat_completion(self, full_prompt: str, generation: Optional[int] = None) -> Any:
        """Create a chat completion under ``generation`` (see ``_start_request``). Implemented by subclasses."""
        raise NotImplementedError

    def create_chat_completion_stream(
        self, full_prompt: str, generation: Optional[int] = None
    ) -> Iterator[StreamEvent]:
        """Stream a chat completion under ``generation`` (see ``_start_request``). Implemented by subclasses."""
        raise NotImplementedError

    @property
    def conversation_generation(self) -> int:
        """The generation a request starting now belongs to."""
        return self._conversation_generation

    @property
    def turn_token(self) -> str:
        """Identifies this provider's current turn: ``<instance id>:<generation>``.

        The client gets it with every reply and sends it back when it stops or
        times out the turn, so a stop that arrives after the next turn started
        cannot abandon that next turn (see ``abandon_turn``). It also sends it with
        the turn's tool results, which are dropped once the turn is no longer
        current (see ``continue_turn``).
        """
        return self.turn_token_of(self._conversation_generation)

    def turn_token_of(self, generation: int) -> str:
        """The turn token of ``generation`` on this provider."""
        instance_id = self.__dict__.get("_instance_id")
        if instance_id is None:
            instance_id = self.__dict__.setdefault("_instance_id", uuid.uuid4().hex[:12])
        return f"{instance_id}:{generation}"

    def abandon_requests_in_flight(self) -> None:
        """Drop the late replies of every request started so far (conversation reset, new turn, stop).

        The browser's stop only aborts its fetch: the request goes on here, and a
        reply that ends in tool calls would otherwise append those calls and their
        "Awaiting result..." placeholders to whatever conversation is current then.
        Tools ``search_tools`` loaded stay loaded until the conversation is reset.
        """
        with self._history_lock:
            self._conversation_generation += 1
            self._turn_ended = True
            self._close_unanswered_tool_calls()

    def _close_unanswered_tool_calls(self) -> None:
        """Answer the tool calls still awaiting a result: the turn that made them has ended.

        Their results never reach the model (the follow-up request is dropped, or was
        never sent because the turn hit its request limit), so no call is left with
        the "Awaiting result..." placeholder.
        """
        if not getattr(self, "messages", None):
            return  # e.g. a reset while the instance is being built
        for message in self._get_pending_tool_messages():
            if message.get("content") == TOOL_RESULT_PLACEHOLDER:
                message["content"] = TOOL_RESULT_NOT_RETURNED

    def begin_turn(self) -> int:
        """A new user message starts a new turn: whatever is still running for an earlier one is abandoned.

        Returns the new turn's generation, which the request runs under.
        """
        with self._history_lock:
            self.abandon_requests_in_flight()
            self._remove_images_of_earlier_turns()
            self._turn_ended = False
            return self._conversation_generation

    def continue_turn(self, turn_token: Optional[str]) -> Optional[int]:
        """The generation a tool-results request of turn ``turn_token`` runs under; None when that turn ended.

        The client sends the turn it got from the server with every tool-results
        request. A stop, a timeout, a new turn or a new conversation processed
        before that request arrived has ended the turn: the request is dropped,
        so the stopped turn's next reply never lands after the partial message.
        A request without a turn (an older client) continues the current turn
        unless that turn was stopped or the conversation reset since.
        """
        with self._history_lock:
            if turn_token is None:
                return None if self._turn_ended else self._conversation_generation
            return self._conversation_generation if turn_token == self.turn_token else None

    def abandon_turn(self, turn_token: str, partial_message: str) -> bool:
        """Abandon the turn ``turn_token`` (stop or client timeout), keeping its partial text.

        Returns False, changing nothing, when that turn is no longer the current
        one: a stop that arrives after the next message was sent must neither drop
        the new turn nor add the old turn's text after the new message.
        """
        with self._history_lock:
            if turn_token != self.turn_token:
                return False
            self.add_partial_assistant_message(partial_message)
            return True

    def _start_request(self, generation: Optional[int], prepare: Callable[[], None]) -> Optional[int]:
        """Run ``prepare`` (add the prompt to the history) for a request of ``generation``.

        ``generation`` is the one the route claimed for the request (None: the
        current one), so the route and the provider agree on it even when a stop
        lands between them. Returns it, or None, without preparing anything, when
        that generation was abandoned already. Providers call this eagerly, before
        their stream is iterated, so a stop that follows the route's turn event
        always finds the prompt in the history.
        """
        with self._history_lock:
            if generation is None:
                generation = self._conversation_generation
            if self._drop_abandoned_reply(generation):
                return None
            prepare()
            return generation

    def _messages_for_request(self, messages: Optional[Sequence[MessageDict]] = None) -> List[MessageDict]:
        """The history as sent to the model: consecutive user messages are merged into one.

        A turn stopped before any text leaves its user message without a reply, so
        the next one follows it directly. Several chat templates (Gemma, Mistral)
        and APIs require user and assistant turns to alternate; the history itself
        keeps both messages as they were sent.
        """
        merged: List[MessageDict] = []
        for message in self.messages if messages is None else messages:
            previous = merged[-1] if merged else None
            if previous is not None and _is_plain_user_message(previous) and _is_plain_user_message(message):
                merged[-1] = {**previous, "content": _join_user_contents(previous["content"], message["content"])}
            else:
                merged.append(message)
        return merged

    @contextmanager
    def _reply_guard(self, generation: int) -> Iterator[bool]:
        """Yield whether the reply of a request started under ``generation`` may update the history.

        Held across the check and the update, so a stop or reset cannot land in between.
        """
        with self._history_lock:
            yield not self._drop_abandoned_reply(generation)

    def _stream_error_events(
        self, exc: Exception, default: str, streamed_text: str, metrics: ResponseMetricsTracker
    ) -> Iterator[StreamEvent]:
        """The closing events of a request that failed while streaming.

        The client shows ``ai_message`` only when no text was streamed, so after a partial
        reply the message is streamed too; otherwise the reply would look complete.
        """
        message = stream_error_user_message(exc, default)
        yield {"type": "token", "text": f"\n\n{message}" if streamed_text.strip() else "\n"}
        yield {
            "type": "final",
            "ai_message": message,
            "ai_tool_calls": [],
            "finish_reason": "error",
            "metrics": dict(self._finish_response_metrics(metrics, "error", 0, error=str(exc))),
        }

    def _abandoned_final_event(self, metrics: Optional[ResponseMetricsTracker] = None) -> StreamEvent:
        """The final event of a dropped reply: nothing to show or run (the request's metrics are kept)."""
        event: Dict[str, Any] = {"type": "final", "ai_message": "", "ai_tool_calls": [], "finish_reason": "abandoned"}
        if metrics is not None:
            event["metrics"] = dict(self._finish_response_metrics(metrics, "abandoned", 0))
        return event

    def is_abandoned(self, generation: int) -> bool:
        """True when a request started under ``generation`` was abandoned since."""
        return generation != self._conversation_generation

    def _drop_abandoned_reply(self, generation: int) -> bool:
        """True (and logged) when the reply of a request started under ``generation`` must be dropped."""
        if not self.is_abandoned(generation):
            return False
        _logger.info(
            "[%s] Dropped the reply of a request whose turn was stopped or whose conversation was reset",
            type(self).__name__,
        )
        return True

    def reset_conversation(self) -> None:
        """Reset the conversation history to start a new session."""
        with self._history_lock:
            self.abandon_requests_in_flight()
            self._unload_searched_tools()
            self.messages = [{"role": "developer", "content": self._build_system_prompt()}]
            self._last_canvas_state = None

    def restore_conversation(self, history: Sequence[HistoryTurn]) -> None:
        """Start over from restored plain-text turns (e.g. a chat loaded with a workspace).

        Resets the conversation (subclasses clear their own state in their
        ``reset_conversation``), then appends each ``{"role", "content"}`` turn as given.
        """
        with self._history_lock:
            self.reset_conversation()
            for turn in history:
                self.messages.append({"role": turn["role"], "content": turn["content"]})

    def add_partial_assistant_message(self, content: str) -> None:
        """Add a partial assistant message that was interrupted by the user.

        The client sends it when the user stops a turn, so the request still running
        for that turn is abandoned: its reply must not land in the history later.
        """
        with self._history_lock:
            self.abandon_requests_in_flight()
            if content and content.strip():
                self.messages.append({"role": "assistant", "content": content})

    def set_model(self, identifier: str) -> None:
        """Set the AI model by identifier string."""
        if str(self.model) != identifier:
            self.model = AIModel.from_identifier(identifier)
            msg = f"API model updated to: {identifier}"
            print(msg)  # Console output
            _logger.info(msg)  # File logging

    def _remove_canvas_state_from_user_messages(self) -> None:
        """Remove canvas state from user messages in the conversation history.

        JSON prompts lose their state in every user message. A <canvas> block is
        kept on the latest user message, where tool results report changes
        against it, and is removed from older ones.
        """
        self._strip_canvas_blocks(keep_latest=True)
        for message in reversed(self.messages):
            if message.get("role") == "user" and "content" in message:
                content = message["content"]

                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            text_content = part.get("text", "")
                            if "canvas_state" not in text_content:
                                continue
                            try:
                                text_json = json.loads(text_content)
                                if isinstance(text_json, dict):
                                    text_json.pop("canvas_state", None)
                                    text_json.pop("canvas_state_summary", None)
                                    part["text"] = json.dumps(text_json)
                            except json.JSONDecodeError:
                                pass
                    continue

                if isinstance(content, str) and "canvas_state" in content:
                    try:
                        message_content_json = json.loads(content)
                        if isinstance(message_content_json, dict):
                            message_content_json.pop("canvas_state", None)
                            message_content_json.pop("canvas_state_summary", None)
                            message["content"] = json.dumps(message_content_json)
                    except json.JSONDecodeError:
                        pass

    def _strip_canvas_blocks(self, keep_latest: bool) -> None:
        """Remove the leading <canvas> block from user messages (optionally not the latest one)."""
        user_messages = [m for m in self.messages if m.get("role") == "user"]
        if keep_latest:
            user_messages = user_messages[:-1]
        for message in user_messages:
            content = message.get("content")
            if isinstance(content, str):
                message["content"] = _LEADING_CANVAS_BLOCK.sub("", content, count=1)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                        part["text"] = _LEADING_CANVAS_BLOCK.sub("", part["text"], count=1)

    def _remove_images_from_user_messages(self) -> None:
        """Remove image content from the user messages in the conversation history.

        This reduces token usage: every provider resends this history with each request.
        While the current turn still waits for tool results, its own message keeps its
        images, and so do the unanswered messages right before it: the model has not
        finished the request they belong to, and the client sends them only once.
        """
        end = len(self.messages)
        if self.messages and self.messages[-1].get("role") == "tool":
            while end > 0 and self.messages[end - 1].get("role") != "user":
                end -= 1
            while end > 0 and self.messages[end - 1].get("role") == "user":
                end -= 1
        self._strip_images([message for message in self.messages[:end] if message.get("role") == "user"])

    def _remove_images_of_earlier_turns(self) -> None:
        """Remove the images of a turn that was stopped or failed after a tool round.

        Only a finished reply cleans the history. A message the model never answered at all
        keeps its images: it is sent again together with the next one.
        """
        messages = getattr(self, "messages", None) or []
        answered = [index for index, message in enumerate(messages) if message.get("role") == "assistant"]
        if answered:
            self._strip_images([m for m in messages[: answered[-1]] if m.get("role") == "user"])

    @staticmethod
    def _strip_images(user_messages: Sequence[MessageDict]) -> None:
        """Replace the content parts of these user messages by their text."""
        for message in user_messages:
            if "content" in message:
                content = message["content"]
                if not isinstance(content, list):
                    continue
                text_parts = [part for part in content if isinstance(part, dict) and part.get("type") == "text"]
                if text_parts:
                    text_part = text_parts[0]
                    message["content"] = text_part.get("text", "")

    def _clean_conversation_history(self) -> None:
        """Clean up the conversation history by removing canvas states and images."""
        _logger.debug(f"All messages BEFORE removing canvas_state: \n{self.messages}\n\n")
        self._remove_canvas_state_from_user_messages()
        self._remove_images_from_user_messages()

    def _create_enhanced_prompt_with_image(
        self,
        user_message: str,
        attached_images: Optional[List[str]] = None,
        canvas_snapshot: Optional[str] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """Create an enhanced prompt that includes text and optional images.

        Args:
            user_message: The text message from the user
            attached_images: Optional list of data URL images attached by the user
            canvas_snapshot: Optional data URL of the canvas captured in the browser (vision toggle)

        Returns:
            List of content parts for the message, or None if no images available
        """
        content: List[Dict[str, Any]] = [{"type": "text", "text": user_message}]
        images: List[str] = []
        if canvas_snapshot:
            images.append(canvas_snapshot)
        if attached_images:
            images.extend(attached_images)

        # Images are data URLs produced by the browser (canvas snapshot first).
        for img_url in images:
            if isinstance(img_url, str) and img_url.startswith("data:image"):
                content.append({"type": "image_url", "image_url": {"url": img_url}})

        return content if len(content) > 1 else None

    # The only form the browser sends the vision snapshot in (the routes reject anything else).
    CANVAS_SNAPSHOT_DATA_URL_PREFIX = "data:image/png;base64,"

    @staticmethod
    def _extract_canvas_snapshot(prompt_json: Dict[str, Any]) -> Optional[str]:
        """Return the browser-captured canvas image (a base64 PNG data URL) when vision is on, else None."""
        if not prompt_json.get("use_vision"):
            return None
        snapshot = prompt_json.get("canvas_snapshot")
        if isinstance(snapshot, str) and snapshot.startswith(OpenAIAPIBase.CANVAS_SNAPSHOT_DATA_URL_PREFIX):
            return snapshot
        return None

    def _prepare_message_content(self, full_prompt: str) -> MessageContent:
        """Prepare message content with optional canvas image for vision-enabled messages.

        Handles both vision toggle (canvas snapshot) and user-attached images.
        Images work independently: attached images are sent regardless of vision toggle.
        """
        canvas_format = self._get_canvas_format()
        if canvas_format == "json":
            return self._prepare_json_message_content(full_prompt)
        return self._prepare_canvas_block_message_content(full_prompt, canvas_format)

    def _prepare_canvas_block_message_content(self, full_prompt: str, canvas_format: CanvasFormat) -> MessageContent:
        """Build the <canvas> block plus the user's text, with images when requested."""
        telemetry_enabled = self._is_canvas_summary_telemetry_enabled()
        start_time = time.perf_counter() if telemetry_enabled else 0.0
        prompt_json = self._parse_prompt_json(full_prompt)
        if prompt_json is None:
            return full_prompt

        text = self._build_user_text(prompt_json, canvas_format)
        message_content: MessageContent = text
        prompt_kind = "text"
        attached_images = self._extract_attached_images(prompt_json)
        canvas_snapshot = self._extract_canvas_snapshot(prompt_json)
        if canvas_snapshot or attached_images:
            prompt_kind = "multimodal"
            enhanced_prompt = self._create_enhanced_prompt_with_image(
                user_message=text,
                attached_images=attached_images,
                canvas_snapshot=canvas_snapshot,
            )
            if enhanced_prompt:
                message_content = enhanced_prompt

        if telemetry_enabled:
            self._log_canvas_summary_telemetry(
                full_prompt=full_prompt,
                normalized_prompt=text,
                normalized_prompt_json=None,
                output_content=message_content,
                prompt_kind=prompt_kind,
                elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
            )
        return message_content

    def _build_user_text(self, prompt_json: Dict[str, Any], canvas_format: CanvasFormat) -> str:
        """Return the user's text preceded by the rendered canvas block, if the prompt has a state.

        Older canvas blocks are removed from the history first, so only the newest
        state stays in the conversation.
        """
        user_message = prompt_json.get("user_message")
        text = str(user_message) if user_message is not None else ""
        canvas_state = prompt_json.get("canvas_state")
        if not isinstance(canvas_state, dict):
            return text
        self._strip_canvas_blocks(keep_latest=False)
        self._record_user_canvas(canvas_state)
        block = self._render_canvas_block(canvas_state, canvas_format)
        return f"{block}\n\n{text}" if text else block

    def _render_canvas_block(self, canvas_state: Dict[str, Any], canvas_format: CanvasFormat) -> str:
        rendered = render_state(canvas_state, canvas_format, self._get_canvas_budget_tokens())
        return f"{CANVAS_BLOCK_START}\n{rendered}\n{CANVAS_BLOCK_END}"

    def _record_user_canvas(self, canvas_state: Dict[str, Any]) -> None:
        """Remember the canvas sent with a user message; the next tool batch is measured against it.

        User messages never carry a view note: the user's view, and anything the user loaded
        or drew, is the user's business. Notes older than the previous turn leave the history.
        """
        self._strip_view_notes()
        self._last_canvas_state = canvas_state

    def _next_view_note(self, canvas_state: Dict[str, Any]) -> Optional[str]:
        """The view note for a tool batch's canvas (see canvas_view_note.view_note), then remember it."""
        note: Optional[str] = view_note(self._last_canvas_state, canvas_state)
        self._last_canvas_state = canvas_state
        return note

    def _strip_view_notes(self) -> None:
        """Remove "View note:" lines older than the previous turn from the tool messages.

        The previous turn keeps its notes: the user's new message may answer one ("yes,
        zoom"), and its suggested view must still be there.
        """
        users = [index for index, message in enumerate(self.messages) if message.get("role") == "user"]
        previous_turn_start = users[-1] if users else 0
        for message in self.messages[:previous_turn_start]:
            content = message.get("content")
            if message.get("role") == "tool" and isinstance(content, str):
                message["content"] = _without_view_note_lines(content)

    @staticmethod
    def _extract_attached_images(prompt_json: Dict[str, Any]) -> Optional[List[str]]:
        attached_images_raw = prompt_json.get("attached_images")
        if not isinstance(attached_images_raw, list):
            return None
        return [img for img in attached_images_raw if isinstance(img, str)]

    def _get_canvas_format(self) -> CanvasFormat:
        """Return the canvas format from MATHUD_CANVAS_FORMAT, else this provider's default."""
        raw = os.getenv(CANVAS_FORMAT_ENV, "").strip()
        if not raw:
            return self.DEFAULT_CANVAS_FORMAT
        canvas_format = parse_canvas_format(raw)
        if canvas_format is None:
            _logger.warning("Unknown %s value %r; using %r", CANVAS_FORMAT_ENV, raw, self.DEFAULT_CANVAS_FORMAT)
            return self.DEFAULT_CANVAS_FORMAT
        return canvas_format

    def _get_canvas_budget_tokens(self) -> Optional[int]:
        """Return the canvas token budget from MATHUD_CANVAS_BUDGET_TOKENS (0 = unlimited), else the default."""
        raw = os.getenv(CANVAS_BUDGET_ENV, "").strip()
        if not raw:
            return self.DEFAULT_CANVAS_BUDGET_TOKENS
        try:
            budget = int(raw)
        except ValueError:
            _logger.warning("Invalid %s value %r; using %r", CANVAS_BUDGET_ENV, raw, self.DEFAULT_CANVAS_BUDGET_TOKENS)
            return self.DEFAULT_CANVAS_BUDGET_TOKENS
        return budget if budget > 0 else None

    def _prepare_json_message_content(self, full_prompt: str) -> MessageContent:
        """Legacy path: send the prompt JSON (with canvas_state or its summary) as the user message."""
        telemetry_enabled = self._is_canvas_summary_telemetry_enabled()
        start_time = time.perf_counter() if telemetry_enabled else 0.0
        self._record_json_user_canvas(full_prompt)
        normalized_prompt, summary_metrics = self._normalize_prompt_canvas_state_with_metrics(
            without_measurement_keys(full_prompt)
        )
        prompt_kind = "text"
        message_content: MessageContent = normalized_prompt
        prompt_json: Optional[Dict[str, Any]] = None

        try:
            parsed = json.loads(normalized_prompt)
        except json.JSONDecodeError:
            parsed = None

        if isinstance(parsed, dict):
            prompt_json = parsed
            user_message = str(prompt_json.get("user_message", ""))
            attached_images = self._extract_attached_images(prompt_json)
            canvas_snapshot = self._extract_canvas_snapshot(prompt_json)

            # If vision/images are present, use multimodal payload.
            if canvas_snapshot or attached_images:
                prompt_kind = "multimodal"
                enhanced_prompt = self._create_enhanced_prompt_with_image(
                    user_message=user_message,
                    attached_images=attached_images,
                    canvas_snapshot=canvas_snapshot,
                )
                if enhanced_prompt:
                    message_content = enhanced_prompt

        if telemetry_enabled:
            self._log_canvas_summary_telemetry(
                full_prompt=full_prompt,
                normalized_prompt=normalized_prompt,
                normalized_prompt_json=prompt_json,
                output_content=message_content,
                prompt_kind=prompt_kind,
                elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
                summary_metrics=summary_metrics,
            )
        return message_content

    def _record_json_user_canvas(self, full_prompt: str) -> None:
        """json format: remember the user message's canvas_state (see ``_record_user_canvas``)."""
        prompt_json = self._parse_prompt_json(full_prompt)
        canvas_state = prompt_json.get("canvas_state") if prompt_json is not None else None
        if isinstance(canvas_state, dict):
            self._record_user_canvas(canvas_state)

    def _normalize_prompt_canvas_state(self, full_prompt: str) -> str:
        """Normalize prompt canvas payload according to summary mode."""
        return self._normalize_prompt_canvas_state_with_metrics(full_prompt)[0]

    def _normalize_prompt_canvas_state_with_metrics(self, full_prompt: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Normalize the prompt; also return the summary size metrics (telemetry only, never sent)."""
        mode = self._get_canvas_summary_mode()
        if mode == "off":
            return full_prompt, None

        prompt_json = self._parse_prompt_json(full_prompt)
        if not isinstance(prompt_json, dict):
            return full_prompt, None

        canvas_state = prompt_json.get("canvas_state")
        if not isinstance(canvas_state, dict):
            return full_prompt, None

        # Fast path for hybrid mode: keep small full states untouched and avoid
        # running summarization/comparison machinery.
        if mode == "hybrid":
            full_state_bytes = self._measure_canvas_state_bytes(canvas_state)
            if self._should_include_full_state_in_hybrid(full_state_bytes):
                return full_prompt, None

        comparison = compare_canvas_states(canvas_state)
        metrics = comparison.get("metrics", {})
        # If we reach this point, hybrid-under-threshold has already returned
        # via the fast path above, so the full state is always replaced.
        prompt_json["canvas_state_summary"] = {
            "mode": mode,
            "includes_full_state": False,
            "state": comparison.get("summary", {}),
        }
        del prompt_json["canvas_state"]

        return json.dumps(prompt_json), metrics if isinstance(metrics, dict) else None

    def _get_canvas_summary_mode(self) -> str:
        raw_mode = os.getenv(self.CANVAS_SUMMARY_MODE_ENV, self.DEFAULT_CANVAS_SUMMARY_MODE).strip().lower()
        if raw_mode in ("off", "hybrid", "summary_only"):
            return raw_mode
        return self.DEFAULT_CANVAS_SUMMARY_MODE

    def _get_canvas_hybrid_full_max_bytes(self) -> int:
        raw_limit = os.getenv(self.CANVAS_HYBRID_MAX_BYTES_ENV, str(self.DEFAULT_CANVAS_HYBRID_FULL_MAX_BYTES))
        try:
            value = int(raw_limit)
            if value <= 0:
                raise ValueError
            return value
        except (TypeError, ValueError):
            return self.DEFAULT_CANVAS_HYBRID_FULL_MAX_BYTES

    def _should_include_full_state_in_hybrid(self, full_bytes: int) -> bool:
        if full_bytes <= 0:
            return False
        return full_bytes <= self._get_canvas_hybrid_full_max_bytes()

    def _measure_canvas_state_bytes(self, canvas_state: Dict[str, Any]) -> int:
        try:
            return len(json.dumps(canvas_state, separators=(",", ":"), sort_keys=True).encode("utf-8"))
        except (TypeError, ValueError):
            return 0

    def _is_canvas_summary_telemetry_enabled(self) -> bool:
        raw = os.getenv(self.CANVAS_SUMMARY_TELEMETRY_ENV, "").strip().lower()
        return raw in {"1", "true", "yes", "on"}

    def _log_canvas_summary_telemetry(
        self,
        *,
        full_prompt: str,
        normalized_prompt: str,
        normalized_prompt_json: Optional[Dict[str, Any]],
        output_content: MessageContent,
        prompt_kind: str,
        elapsed_ms: float,
        summary_metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        full_prompt_bytes = len(full_prompt.encode("utf-8"))
        normalized_prompt_bytes = len(normalized_prompt.encode("utf-8"))
        output_payload_bytes = normalized_prompt_bytes
        if isinstance(output_content, str):
            output_payload_bytes = len(output_content.encode("utf-8"))
        elif isinstance(output_content, list):
            try:
                output_payload_bytes = len(
                    json.dumps(output_content, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                )
            except (TypeError, ValueError):
                output_payload_bytes = normalized_prompt_bytes

        reduction_pct = 0.0
        if full_prompt_bytes > 0:
            reduction_pct = round((1.0 - (output_payload_bytes / float(full_prompt_bytes))) * 100.0, 2)

        mode = self._get_canvas_summary_mode()
        includes_full_state: Optional[bool] = None
        if isinstance(normalized_prompt_json, dict):
            summary_payload = normalized_prompt_json.get("canvas_state_summary")
            if isinstance(summary_payload, dict):
                includes_full_state_raw = summary_payload.get("includes_full_state")
                if isinstance(includes_full_state_raw, bool):
                    includes_full_state = includes_full_state_raw
            elif mode == "hybrid" and isinstance(normalized_prompt_json.get("canvas_state"), dict):
                includes_full_state = True

        telemetry_payload: Dict[str, Any] = {
            "canvas_format": self._get_canvas_format(),
            "mode": mode,
            "prompt_kind": prompt_kind,
            "normalize_elapsed_ms": round(elapsed_ms, 2),
            "input_bytes": full_prompt_bytes,
            "normalized_prompt_bytes": normalized_prompt_bytes,
            "output_payload_bytes": output_payload_bytes,
            "input_estimated_tokens": estimate_tokens_from_bytes(full_prompt_bytes),
            "normalized_prompt_estimated_tokens": estimate_tokens_from_bytes(normalized_prompt_bytes),
            "output_payload_estimated_tokens": estimate_tokens_from_bytes(output_payload_bytes),
            "reduction_pct": reduction_pct,
            "includes_full_state": includes_full_state,
        }
        if summary_metrics is not None:
            telemetry_payload["summary_metrics"] = summary_metrics

        _logger.info("canvas_prompt_telemetry %s", json.dumps(telemetry_payload, sort_keys=True))

    def _create_error_response(
        self,
        error_message: str = "I encountered an error processing your request. Please try again.",
    ) -> SimpleNamespace:
        """Create an error response that matches OpenAI's response structure."""
        return SimpleNamespace(message=SimpleNamespace(content=error_message, tool_calls=[]), finish_reason="error")

    def _create_tool_message(self, tool_call_id: Optional[str], content: str) -> MessageDict:
        """Create a tool message in response to a tool call."""
        return {"role": "tool", "tool_call_id": tool_call_id, "content": content}

    def _append_tool_messages(self, tool_calls: Sequence[Any] | None) -> None:
        """Create and append placeholder tool messages for each tool call."""
        if tool_calls:
            for tool_call in tool_calls:
                tool_message = self._create_tool_message(getattr(tool_call, "id", None), TOOL_RESULT_PLACEHOLDER)
                self.messages.append(tool_message)

    def _apply_tool_call_results(self, prompt_json: Dict[str, Any]) -> None:
        """Answer the pending tool calls from a tool-results prompt, then report canvas changes."""
        self._update_tool_messages_with_results(prompt_json["tool_call_results"])
        self._append_canvas_changes(prompt_json.get("canvas_state"))

    def _append_canvas_changes(self, canvas_state: Any) -> None:
        """Append what the tool batch changed on the canvas to the batch's last tool message.

        Runs after every result of the batch has been written, so matching results
        to tool-call ids is unaffected. Nothing is added when the canvas did not
        change; the json canvas format gets only a view note, when there is one.
        """
        canvas_format = self._get_canvas_format()
        if not isinstance(canvas_state, dict):
            return
        pending = self._get_pending_tool_messages()
        if not pending or pending[-1].get("content") == TOOL_RESULT_PLACEHOLDER:
            return
        previous = self._last_canvas_state
        note = self._next_view_note(canvas_state)
        if self._batch_only_steps_through_history(len(pending)):
            note = None  # an undo or redo brings back what was there; nothing new was drawn
        if canvas_format == "json":
            update = note or ""
        else:
            update = render_update(previous, canvas_state, canvas_format, self._get_canvas_budget_tokens(), note)
        if update:
            pending[-1]["content"] = f"{pending[-1]['content']}\n{update}"

    def _batch_only_steps_through_history(self, pending_count: int) -> bool:
        """True when every call of the batch answered by the pending tool messages is an undo or redo."""
        index = len(self.messages) - pending_count - 1
        calls = self.messages[index].get("tool_calls") if index >= 0 else None
        if not isinstance(calls, list) or not calls:
            return False
        names = []
        for call in calls:
            function = call.get("function") if isinstance(call, dict) else getattr(call, "function", None)
            name = function.get("name") if isinstance(function, dict) else getattr(function, "name", None)
            names.append(name)
        return all(name in ("undo", "redo") for name in names)

    def _update_tool_messages_with_results(self, tool_call_results: str) -> None:
        """Update placeholder tool messages with actual results from the client.

        Accepts either a list of per-call entries
        (``[{"tool_call_id": ..., "result": {...}}, ...]`` in call order) or the
        legacy single dict of all results.
        """
        try:
            results = json.loads(tool_call_results)
        except (json.JSONDecodeError, TypeError):
            return

        pending = self._get_pending_tool_messages()
        if isinstance(results, list):
            self._apply_per_call_results(pending, results)
        elif isinstance(results, dict):
            self._apply_legacy_results(pending, results)

    def record_tool_call_result(self, tool_call_id: Optional[str], content: str) -> bool:
        """Fill the pending placeholder for one tool call id. Returns True if one was updated."""
        if not tool_call_id:
            return False
        for message in self._get_pending_tool_messages():
            if message.get("tool_call_id") == tool_call_id and message.get("content") == TOOL_RESULT_PLACEHOLDER:
                message["content"] = content
                return True
        return False

    def record_tool_call_result_at(self, position: int, call_count: int, content: str) -> bool:
        """Fill the placeholder of the call at ``position`` of the latest batch of ``call_count`` calls.

        For calls without an id: only applies when the pending tool messages line up
        one-to-one with the batch. Returns True if a placeholder was updated.
        """
        pending = self._get_pending_tool_messages()
        if len(pending) != call_count or not 0 <= position < call_count:
            return False
        message = pending[position]
        if message.get("content") != TOOL_RESULT_PLACEHOLDER:
            return False
        message["content"] = content
        return True

    def _get_pending_tool_messages(self) -> List[MessageDict]:
        """Return the trailing run of tool messages answering the latest tool calls."""
        pending: List[MessageDict] = []
        for message in reversed(self.messages):
            if message.get("role") != "tool":
                break
            pending.append(message)
        pending.reverse()
        return pending

    def _apply_per_call_results(self, pending: List[MessageDict], entries: List[Any]) -> None:
        """Write each per-call result into its own tool message, matched by id then by order.

        Only entries without an id fall back to call order; an entry whose id matches
        no awaiting call (e.g. one already answered) is ignored rather than guessed.
        """
        awaiting = [m for m in pending if m.get("content") == TOOL_RESULT_PLACEHOLDER]
        unmatched: List[str] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            content = self._format_tool_result(entry.get("result"))
            tool_call_id = entry.get("tool_call_id")
            if not tool_call_id:
                unmatched.append(content)
                continue
            target = next((m for m in awaiting if m.get("tool_call_id") == tool_call_id), None)
            if target is None:
                _logger.warning("Ignoring a result for unknown tool call id %r", tool_call_id)
                continue
            target["content"] = content
            awaiting.remove(target)

        # Entries without a usable id fall back to call order.
        for message, content in zip(list(awaiting), unmatched):
            message["content"] = content
            awaiting.remove(message)

        for message in awaiting:
            message["content"] = "Error: no result was returned for this tool call."

    def _apply_legacy_results(self, pending: List[MessageDict], results: Dict[str, Any]) -> None:
        """Write a legacy combined results dict into the last tool message still awaiting a result.

        Messages already answered (e.g. with a dropped-call error) keep their content.
        """
        awaiting = [m for m in pending if m.get("content") == TOOL_RESULT_PLACEHOLDER]
        if not awaiting:
            return
        awaiting[-1]["content"] = self._format_tool_result(results)
        for message in awaiting[:-1]:
            message["content"] = "See the combined results in the last tool message of this turn."

    def _format_tool_result(self, result: Any) -> str:
        """Return the tool message content for one result (a ``{result_key: value}`` dict).

        get_current_canvas_state values (``{"type": "canvas_state", "value": state}``)
        are rendered in the configured canvas format; a result holding only such a
        state becomes that text. The client has already applied the call's filters.
        The budget is TOOL_RESULT_BUDGET_MULTIPLIER times the canvas budget, since the
        model asked for the state; objects beyond it are listed as omitted with a note
        to request them by name.
        """
        canvas_format = self._get_canvas_format()
        if canvas_format == "json" or not isinstance(result, dict):
            return json.dumps(result)
        budget = self._get_canvas_budget_tokens()
        if budget is not None:
            budget *= self.TOOL_RESULT_BUDGET_MULTIPLIER
        rendered = {
            key: render_state(value["value"], canvas_format, budget) if _is_canvas_state_result(value) else value
            for key, value in result.items()
        }
        if len(result) == 1 and _is_canvas_state_result(next(iter(result.values()))):
            return str(next(iter(rendered.values())))
        return json.dumps(rendered)

    def _parse_prompt_json(self, full_prompt: str) -> Optional[Dict[str, Any]]:
        """Parse the prompt JSON and return the parsed dict, or None on failure."""
        try:
            prompt_json = json.loads(full_prompt)
            return prompt_json if isinstance(prompt_json, dict) else None
        except (json.JSONDecodeError, TypeError):
            return None
