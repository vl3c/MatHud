"""
MatHud Flask Route Definitions

Defines all Flask application routes for AI communication, workspace management,
and authentication. Handles JSON requests and provides consistent API responses.

Dependencies:
    - flask: Request handling, templating, JSON processing, and session management
    - server.tool_call_processor: OpenAI tool call format conversion
    - server.app_manager: Consistent API response formatting and deployment detection
"""

from __future__ import annotations

import functools
import hmac
import json
import logging
import math
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, Dict, List, Optional, Tuple, TypeVar, Union, cast

from flask import Response, flash, jsonify, redirect, render_template, request, session, stream_with_context, url_for
from flask.typing import ResponseReturnValue

from server.ai_model import AIModel, PROVIDER_OPENAI, PROVIDER_ANTHROPIC, PROVIDER_OPENROUTER, PROVIDER_LOCAL_AGENT
from server.app_manager import AppManager, MatHudFlask
from server.canvas_state_summarizer import compare_canvas_states
from server.config import (
    MAX_ATTACHED_IMAGES,
    MAX_IMAGE_BASE64_BYTES,
)
from server.openai_api_base import OpenAIAPIBase, get_configured_tool_mode
from server.providers import ProviderRegistry, create_provider_instance, is_local_provider
from server.route_helpers import conversation_apis, get_active_provider
from server.tool_argument_validator import ToolArgumentValidator
from server.tool_call_processor import ProcessedToolCall, ToolCallProcessor
from server.tool_search_service import DEFAULT_SEARCH_RESULTS
from server.tts_manager import get_tts_manager
from server.workspace_chat import build_restored_history, sanitize_chat_record

F = TypeVar("F", bound=Callable[..., ResponseReturnValue])

_logger = logging.getLogger(__name__)

JsonValue = Union[str, int, float, bool, None, Dict[str, "JsonValue"], List["JsonValue"]]
JsonObject = Dict[str, JsonValue]
StreamEventDict = Dict[str, JsonValue]

# ===== LOGIN RATE-LIMIT CONSTANTS =====
# Per-IP cooldown between consecutive failed login attempts (seconds).
LOGIN_ATTEMPT_COOLDOWN_SECONDS: float = 5.0
# Prune the per-IP tracking dict once it grows past this many entries.
LOGIN_ATTEMPTS_CLEANUP_THRESHOLD: int = 1000
# Entries older than this (seconds) are removed during cleanup.
LOGIN_ATTEMPTS_CLEANUP_AGE_SECONDS: float = 3600.0
# Global failed-attempt ceiling, independent of source IP. Because per-IP limiting
# keys on request.remote_addr, an attacker behind spoofed X-Forwarded-For headers or
# a distributed set of sources could otherwise brute-force the 6-digit PIN. Once this
# many failures occur across ALL IPs within the rolling window, every login attempt is
# rejected with HTTP 429 until the window drains.
GLOBAL_FAILED_ATTEMPTS_WINDOW_SECONDS: float = 300.0  # 5-minute rolling window
GLOBAL_FAILED_ATTEMPTS_LIMIT: int = 50

# Per-IP login attempt tracking. Format: {ip_address: last_failed_attempt_timestamp}
login_attempts: Dict[str, float] = {}
# Timestamps of recent failed login attempts across all IPs (for the global ceiling).
global_failed_attempts: List[float] = []
ToolCallList = List[ProcessedToolCall]


def _prune_global_failed_attempts(current_time: float) -> None:
    """Drop failed-attempt timestamps that have aged out of the global window."""
    cutoff = current_time - GLOBAL_FAILED_ATTEMPTS_WINDOW_SECONDS
    while global_failed_attempts and global_failed_attempts[0] < cutoff:
        global_failed_attempts.pop(0)


def _cleanup_login_attempts(current_time: float) -> None:
    """Prune stale per-IP entries once the tracking dict grows too large."""
    if len(login_attempts) <= LOGIN_ATTEMPTS_CLEANUP_THRESHOLD:
        return
    cutoff = current_time - LOGIN_ATTEMPTS_CLEANUP_AGE_SECONDS
    for ip, timestamp in list(login_attempts.items()):
        if timestamp < cutoff:
            del login_attempts[ip]


def reset_login_rate_limit_state() -> None:
    """Reset all module-level login rate-limit state (used by tests)."""
    login_attempts.clear()
    global_failed_attempts.clear()


def validate_attached_images(images: Optional[List[str]]) -> Optional[Tuple[Response, int]]:
    """Enforce server-side limits on attached images.

    Args:
        images: List of base64 data-URL image strings, or None.

    Returns:
        An error response tuple if a limit is violated, otherwise None.
    """
    if not images:
        return None
    if len(images) > MAX_ATTACHED_IMAGES:
        return AppManager.make_response(
            message=f"Too many attached images (maximum {MAX_ATTACHED_IMAGES})",
            status="error",
            code=400,
        )
    for image in images:
        if len(image) > MAX_IMAGE_BASE64_BYTES:
            return AppManager.make_response(
                message=f"Attached image exceeds the maximum size of {MAX_IMAGE_BASE64_BYTES} bytes",
                status="error",
                code=400,
            )
    return None


def validate_canvas_snapshot(snapshot: object) -> Optional[Tuple[Response, int]]:
    """Check the browser-captured vision snapshot: a base64 PNG data URL within the per-image size cap.

    Args:
        snapshot: The ``canvas_snapshot`` value from the prompt JSON (a data URL), or None.

    Returns:
        An error response tuple if the snapshot is not a base64 PNG data URL or is too large, otherwise None.
    """
    if snapshot is None:
        return None
    if not isinstance(snapshot, str) or not snapshot.startswith(OpenAIAPIBase.CANVAS_SNAPSHOT_DATA_URL_PREFIX):
        return AppManager.make_response(
            message="Canvas snapshot must be a base64 PNG data URL",
            status="error",
            code=400,
        )
    if len(snapshot) > MAX_IMAGE_BASE64_BYTES:
        return AppManager.make_response(
            message=f"Canvas snapshot exceeds the maximum size of {MAX_IMAGE_BASE64_BYTES} bytes",
            status="error",
            code=400,
        )
    return None


def get_provider_for_model(app: MatHudFlask, model_id: str) -> OpenAIAPIBase:
    """Get or create the appropriate provider instance for a model.

    Args:
        app: The Flask application instance
        model_id: The model identifier

    Returns:
        The API provider instance for the model
    """
    model = AIModel.from_identifier(model_id)
    provider_name = model.provider

    # For OpenAI, use the existing api instances
    if provider_name == PROVIDER_OPENAI:
        if model.is_reasoning_model:
            return app.responses_api
        return app.ai_api

    # For other providers, use lazy-loaded instances
    if provider_name not in app.providers:
        create_kwargs: Dict[str, Any] = {"model": model}
        # Keep providers in search-first mode by default to reduce initial tool payload
        # (MATHUD_TOOL_EXPOSURE=full exposes every tool). Local providers read the
        # setting themselves and take no tool_mode argument.
        if not is_local_provider(provider_name):
            create_kwargs["tool_mode"] = get_configured_tool_mode()

        provider_instance = create_provider_instance(provider_name, **create_kwargs)
        if provider_instance is None:
            raise ValueError(
                f"Provider '{provider_name}' is not available. Check that the API key is configured in .env."
            )
        app.providers[provider_name] = provider_instance

    # Update the model on the cached provider instance
    provider = app.providers[provider_name]
    provider.set_model(model_id)
    return provider


def _prepare_tool_calls(
    app: MatHudFlask,
    tool_calls: List[Dict[str, Any]],
    provider: Optional[OpenAIAPIBase] = None,
) -> List[Dict[str, Any]]:
    """A model reply's tool calls as the client gets them.

    Every route that hands a reply's tool calls to the client (streaming or not)
    comes here: null spelled as a string (``"null"``, ``"None"``, ``"undefined"``)
    becomes null wherever the tool's schema allows null
    (``ToolArgumentValidator.normalize_tool_calls``), then ``search_tools`` is
    intercepted. The conversation history keeps the calls as the model sent them.
    """
    normalized = ToolArgumentValidator.normalize_tool_calls(tool_calls)
    return _intercept_search_tools(app, normalized, provider)


def _intercept_search_tools(
    app: MatHudFlask,
    tool_calls: List[Dict[str, Any]],
    provider: Optional[OpenAIAPIBase] = None,
) -> List[Dict[str, Any]]:
    """Intercept search_tools calls and filter other tool calls.

    When search_tools is called alongside other tools, this function:
    1. Executes every search_tools call of the reply server-side
    2. Loads the tools they found (added to those already loaded)
    3. Filters out tool calls to tools that are not loaded

    Args:
        app: The Flask application instance.
        tool_calls: List of tool calls from the AI response.
        provider: The current API provider (uses its client/model for search).

    Returns:
        Filtered list of tool calls (only allowed tools).
    """
    from server.tool_search_service import ToolSearchService
    from server.openai_api_base import ESSENTIAL_TOOLS

    search_calls = _find_search_tools_calls(tool_calls)

    if not search_calls:
        return tool_calls  # No search_tools, return as-is

    active_provider = provider or app.ai_api
    if active_provider.get_tool_mode() == "full":
        return tool_calls  # Every tool is already loaded; nothing to inject or filter

    searches = [_extract_search_query_and_limit(call) for call in search_calls]
    searches = [(query, max_results) for query, max_results in searches if query]

    if not searches:
        return tool_calls  # No query, return as-is

    # Execute search_tools server-side using the current provider's client/model
    try:
        service = ToolSearchService(
            client=active_provider.client,
            default_model=active_provider.get_model(),
        )
        result = _merge_tool_lists(
            service.search_tools(query=query, max_results=max_results) for query, max_results in searches
        )

        # Tools loaded before this reply stay callable in it, even when this search
        # replaces them (see OpenAIAPIBase.inject_tools); this search's tools count once loaded.
        allowed_names = set(ESSENTIAL_TOOLS)
        allowed_names.update(active_provider.loaded_tool_names())

        # Inject tools into shared APIs and the active provider (if distinct).
        if result:
            app.ai_api.inject_tools(result, include_essentials=True)
            app.responses_api.inject_tools(result, include_essentials=True)
            if provider is not None and provider not in (app.ai_api, app.responses_api):
                provider.inject_tools(result, include_essentials=True)
        allowed_names.update(active_provider.loaded_tool_names())

        filtered_calls = _filter_tool_calls_by_allowed_names(tool_calls, allowed_names)
        _report_dropped_tool_calls(app, provider, tool_calls, filtered_calls)
        return filtered_calls

    except Exception:
        _logger.exception("search_tools interception failed; returning original tool calls")
        return tool_calls  # On error, return original calls


def _tool_call_name(call: Dict[str, Any]) -> Optional[str]:
    """Extract a tool call function name from normalized or nested shapes."""
    function_name = call.get("function_name")
    if isinstance(function_name, str):
        return function_name
    function = call.get("function")
    if isinstance(function, dict):
        nested_name = function.get("name")
        if isinstance(nested_name, str):
            return nested_name
    return None


def _find_search_tools_calls(tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return every search_tools call, in order."""
    return [call for call in tool_calls if _tool_call_name(call) == "search_tools"]


def _merge_tool_lists(tool_lists: Iterable[Sequence[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Concatenate tool definitions, keeping the first occurrence of each tool name."""
    merged: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for tools in tool_lists:
        for tool in tools:
            name = tool.get("function", {}).get("name")
            if isinstance(name, str) and name not in seen:
                seen.add(name)
                merged.append(tool)
    return merged


def _normalize_search_tools_args(call: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize search_tools arguments to a dictionary."""
    args = call.get("arguments", {})
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            loaded = json.loads(args)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            pass
    return {}


def _extract_search_query_and_limit(call: Dict[str, Any]) -> tuple[str, int]:
    """Extract (query, max_results) from a search_tools call."""
    args = _normalize_search_tools_args(call)
    query = args.get("query", "")
    if not isinstance(query, str):
        query = ""
    raw_max_results = args.get("max_results")
    if isinstance(raw_max_results, int) and not isinstance(raw_max_results, bool):
        max_results = raw_max_results
    else:
        max_results = DEFAULT_SEARCH_RESULTS
    return query, max_results


def _filter_tool_calls_by_allowed_names(
    tool_calls: List[Dict[str, Any]],
    allowed_names: set[str],
) -> List[Dict[str, Any]]:
    """Filter tool calls by allowed function names."""
    filtered_calls: List[Dict[str, Any]] = []
    for call in tool_calls:
        if _tool_call_name(call) in allowed_names:
            filtered_calls.append(call)
    return filtered_calls


def _report_dropped_tool_calls(
    app: MatHudFlask,
    provider: Optional[OpenAIAPIBase],
    tool_calls: List[Dict[str, Any]],
    filtered_calls: List[Dict[str, Any]],
) -> None:
    """Answer each filtered-out tool call with an explicit error instead of dropping it silently.

    The provider already holds a placeholder tool message for every call it returned, so
    the error is written there; the client never sees (or executes) the dropped call.
    A call without an id is answered by its position in the active provider's batch.
    """
    apis = [app.ai_api, app.responses_api]
    if provider is not None and provider not in apis:
        apis.append(provider)
    active_provider = provider or app.ai_api
    for position, call in enumerate(tool_calls):
        if any(call is kept for kept in filtered_calls):
            continue
        name = _tool_call_name(call) or "unknown"
        message = f"Error: tool '{name}' is not loaded; call search_tools first to load it."
        _logger.warning("Dropped call to tool '%s' that is not loaded by search_tools", name)
        tool_call_id = call.get("id")
        if not tool_call_id:
            active_provider.record_tool_call_result_at(position, len(tool_calls), message)
            continue
        for api in apis:
            api.record_tool_call_result(tool_call_id, message)


def _maybe_inject_search_tools(api: OpenAIAPIBase, tool_call_results: str) -> None:
    """Inject tools if search_tools was called in the previous turn.

    Parses the tool_call_results JSON and looks for a search_tools result.
    If found, extracts the tools array and injects them into the API client.

    Args:
        api: The OpenAI API instance to inject tools into.
        tool_call_results: JSON string containing tool call results.
    """
    if api.get_tool_mode() == "full":
        return  # Every tool is already loaded; injecting would shrink the set
    tools = _extract_injectable_tools(tool_call_results)
    if tools:
        api.inject_tools(tools, include_essentials=True)


def _extract_injectable_tools(tool_call_results: str) -> Optional[List[Dict[str, Any]]]:
    """The tools every search_tools result in a tool_call_results JSON string found.

    A result lists tool names (see ``ToolSearchService.search_tools_formatted``);
    names of unknown tools and any other entries are ignored, so only the app's own
    tool definitions are loaded.
    """
    try:
        results = json.loads(tool_call_results)
    except (json.JSONDecodeError, TypeError):
        return None
    if isinstance(results, list):
        # Per-call shape: [{"tool_call_id": ..., "result": {key: value}}, ...]
        merged: Dict[str, Any] = {}
        for entry in results:
            if isinstance(entry, dict) and isinstance(entry.get("result"), dict):
                merged.update(entry["result"])
        results = merged
    if not isinstance(results, dict):
        return None

    found: List[List[Dict[str, Any]]] = []
    for result in results.values():
        if not (isinstance(result, dict) and "tools" in result and "query" in result):
            continue
        tools = result.get("tools")
        if isinstance(tools, list):
            found.append(_resolve_tool_names(tools))
    found_tools = _merge_tool_lists(found)
    return found_tools or None


def _resolve_tool_names(entries: List[Any]) -> List[Dict[str, Any]]:
    """The app's tool definitions for the tool names among a search result's entries."""
    from server.tool_search_service import ToolSearchService

    tools: List[Dict[str, Any]] = []
    for entry in entries:
        tool = ToolSearchService.get_tool_by_name(entry) if isinstance(entry, str) else None
        if tool is not None:
            tools.append(cast(Dict[str, Any], tool))
    return tools


def _unload_tools_after_error(app: MatHudFlask, provider: Optional[OpenAIAPIBase]) -> None:
    """Unload the tools ``search_tools`` loaded once a request failed.

    Loaded tools otherwise stay for the whole conversation, so a tool the provider
    rejects (a schema it does not accept, for instance) would fail every later
    request; the next request starts from the default tools instead.
    """
    apis = [app.ai_api, app.responses_api]
    if provider is not None and provider not in apis:
        apis.append(provider)
    for api in apis:
        if api.has_injected_tools():
            api.reset_tools()


def _record_response_metrics(app: MatHudFlask, metrics: Any, tool_call_results: Any) -> Optional[Dict[str, Any]]:
    """Tag a request's metrics with what started the request and log them as a JSON line.

    ``request_kind`` is ``user_message`` for the first request of a turn and
    ``tool_results`` for the follow-up requests that answer tool calls, so the
    log can be grouped into turns. Returns the tagged metrics, or None.
    """
    if not isinstance(metrics, dict):
        return None
    has_tool_results = isinstance(tool_call_results, str) and bool(tool_call_results)
    metrics["request_kind"] = "tool_results" if has_tool_results else "user_message"
    try:
        app.log_manager.log_response_metrics(metrics)
    except Exception:
        _logger.exception("Failed to log response metrics")
    return cast(Dict[str, Any], metrics)


def require_auth(f: F) -> F:
    """Decorator to require authentication for routes when deployed.

    Only enforces authentication when running in deployed environments.
    In development mode, allows unrestricted access.

    Args:
        f: The route function to protect

    Returns:
        Wrapped function that checks authentication before proceeding
    """

    @functools.wraps(f)
    def decorated_function(*args: Any, **kwargs: Any) -> ResponseReturnValue:
        # Require authentication when deployed or explicitly enabled
        if AppManager.requires_auth():
            if not session.get("authenticated"):
                return redirect(url_for("login"))
        return f(*args, **kwargs)

    return cast(F, decorated_function)


class RequestCounter:
    """Counts the model requests that are running (thread-safe)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count = 0

    @property
    def count(self) -> int:
        return self._count

    def enter(self) -> None:
        with self._lock:
            self._count += 1

    def leave(self) -> None:
        with self._lock:
            self._count = max(self._count - 1, 0)


# The last event of a stream whose turn was abandoned (stopped, timed out, a new turn or
# a new conversation): a client still waiting ends the turn quietly.
ABANDONED_FINAL_EVENT: Dict[str, JsonValue] = {
    "type": "final",
    "ai_message": "",
    "ai_tool_calls": [],
    "finish_reason": "abandoned",
}


def _abandoned_reply_response() -> ResponseReturnValue:
    """The reply to a request abandoned by a stop or a new conversation: nothing to show or run."""
    return AppManager.make_response(
        data={"ai_message": "", "ai_tool_calls": [], "finish_reason": "abandoned", "metrics": None}
    )


def _api_instances(app: MatHudFlask) -> List[OpenAIAPIBase]:
    """Every provider instance that keeps a conversation, each once."""
    apis: List[OpenAIAPIBase] = []
    for api in [app.ai_api, app.responses_api, *app.providers.values()]:
        if all(api is not known for known in apis):
            apis.append(api)
    return apis


def _abandoned_stream_response() -> Response:
    """The stream answering tool results of a turn that already ended: only an abandoned final event."""
    return Response(json.dumps(ABANDONED_FINAL_EVENT) + "\n", mimetype="application/x-ndjson")


def _claim_generation(
    request_api: OpenAIAPIBase,
    tool_call_results: Any,
    request_turn: Any,
) -> Optional[int]:
    """The conversation generation a request runs under, or None when its turn already ended.

    A request with a new user message starts a new turn: whatever an earlier turn
    still runs is abandoned (tools its ``search_tools`` calls loaded stay loaded for
    the rest of the conversation). A request with tool
    results continues the turn ``request_turn`` (the client sends the turn it got
    from the server); once a stop, a timeout or a new conversation has ended that
    turn, the request is dropped. The provider is handed the generation claimed
    here, so the route and the provider never disagree about it.
    """
    if isinstance(tool_call_results, str) and tool_call_results:
        turn = request_turn if isinstance(request_turn, str) and request_turn else None
        return request_api.continue_turn(turn)
    return request_api.begin_turn()


def _inject_searched_tools(app: MatHudFlask, provider: OpenAIAPIBase, tool_call_results: Any) -> None:
    """Load the tools a ``search_tools`` call of the previous request found (see ``_maybe_inject_search_tools``)."""
    if isinstance(tool_call_results, str) and tool_call_results:
        _maybe_inject_search_tools(app.ai_api, tool_call_results)
        _maybe_inject_search_tools(app.responses_api, tool_call_results)
        # Also inject into the active provider if different
        if provider not in (app.ai_api, app.responses_api):
            _maybe_inject_search_tools(provider, tool_call_results)


def register_routes(app: MatHudFlask) -> None:
    """Register all routes with the Flask application.

    Configures all application endpoints including main page, AI communication,
    workspace operations, and authentication routes.

    Args:
        app: Flask application instance
    """
    in_flight = RequestCounter()

    @app.route("/login", methods=["GET", "POST"])
    def login() -> ResponseReturnValue:
        """Handle user authentication with access code."""
        if not AppManager.requires_auth():
            return redirect(url_for("get_index"))

        # If user is already authenticated, redirect to main page
        if session.get("authenticated"):
            return redirect(url_for("get_index"))

        if request.method == "POST":
            # Key per-IP limiting on the real socket peer. The X-Forwarded-For header
            # is client-controlled and MUST NOT be trusted for security decisions;
            # trusting it would let an attacker reset the limiter on every request.
            client_ip = request.remote_addr or "unknown"
            current_time = time.time()

            # Global ceiling: independent of IP so it cannot be bypassed by spoofed
            # X-Forwarded-For values or distributed sources. Once tripped, ALL logins
            # (even from otherwise-clean IPs) are rejected until the window drains.
            _prune_global_failed_attempts(current_time)
            if len(global_failed_attempts) >= GLOBAL_FAILED_ATTEMPTS_LIMIT:
                flash("Too many failed login attempts across all users. Please try again later.")
                return render_template("login.html"), 429

            pin_submitted = request.form.get("pin", "")
            auth_pin = AppManager.get_auth_pin()

            if not auth_pin:
                flash("Authentication not configured")
                return render_template("login.html")

            is_pin_correct = hmac.compare_digest(pin_submitted, auth_pin)

            if is_pin_correct:
                # PIN is correct. Login succeeds immediately.
                session["authenticated"] = True
                login_attempts.pop(client_ip, None)  # Clear any old rate limit.
                return redirect(url_for("get_index"))

            # PIN is incorrect: record the failure globally, then enforce per-IP cooldown.
            global_failed_attempts.append(current_time)

            if client_ip in login_attempts:
                time_since_last_failed = current_time - login_attempts[client_ip]
                if time_since_last_failed < LOGIN_ATTEMPT_COOLDOWN_SECONDS:
                    # Cooldown is ACTIVE. Block and show countdown.
                    remaining_cooldown = LOGIN_ATTEMPT_COOLDOWN_SECONDS - time_since_last_failed
                    display_time = math.ceil(remaining_cooldown)
                    flash(f"Too many attempts. Please wait {display_time} seconds.")
                    return render_template("login.html"), 429

            # No active cooldown. Record this failure and start a new cooldown window.
            login_attempts[client_ip] = current_time
            flash("Invalid access code")
            _cleanup_login_attempts(current_time)
            return render_template("login.html")

        # For GET request
        return render_template("login.html")

    @app.route("/logout")
    def logout() -> ResponseReturnValue:
        """Handle user logout and session cleanup."""
        session.pop("authenticated", None)
        if AppManager.requires_auth():
            return redirect(url_for("login"))
        return redirect(url_for("get_index"))

    @app.route("/auth_status")
    def auth_status() -> ResponseReturnValue:
        """Return authentication status information."""
        return AppManager.make_response(
            data={"auth_required": AppManager.requires_auth(), "authenticated": session.get("authenticated", False)}
        )

    @app.route("/api/available_models", methods=["GET"])
    @require_auth
    def get_available_models() -> ResponseReturnValue:
        """Return models grouped by provider, only for available providers."""
        available = ProviderRegistry.get_available_providers()

        # Re-read the local provider's models: the server hosts one model at a
        # time, so anything discovered earlier is stale once it restarts. Stale
        # entries are dropped only once a refresh has returned replacements,
        # because an unregistered id falls back to the OpenAI provider and a
        # request still naming it would be sent to OpenAI instead of failing.
        if PROVIDER_LOCAL_AGENT in available:
            refreshed = AIModel.refresh_local_models(PROVIDER_LOCAL_AGENT)
            if refreshed:
                AIModel.unregister_local_models(PROVIDER_LOCAL_AGENT, keep=refreshed)

        models_by_provider: Dict[str, List[Dict[str, Any]]] = {
            "local_agent": [],
            "openai": [],
            "anthropic": [],
            "openrouter_paid": [],
            "openrouter_free": [],
        }

        for model_id, config in list(AIModel.MODEL_CONFIGS.items()):
            provider = config.get("provider", PROVIDER_OPENAI)
            has_vision = config.get("has_vision", False)
            display_name = config.get("display_name", model_id)

            if provider not in available:
                continue

            entry: Dict[str, Any] = {
                "id": model_id,
                "has_vision": has_vision,
                "display_name": display_name,
            }

            if provider == PROVIDER_OPENAI:
                models_by_provider["openai"].append(entry)
            elif provider == PROVIDER_ANTHROPIC:
                models_by_provider["anthropic"].append(entry)
            elif provider == PROVIDER_OPENROUTER:
                if model_id.endswith(":free"):
                    models_by_provider["openrouter_free"].append(entry)
                else:
                    models_by_provider["openrouter_paid"].append(entry)
            elif provider == PROVIDER_LOCAL_AGENT:
                models_by_provider["local_agent"].append(entry)

        return jsonify(models_by_provider)

    @app.route("/api/debug/conversation", methods=["GET"])
    @require_auth
    def debug_conversation() -> ResponseReturnValue:
        """Debug endpoint to view conversation history for all providers.

        Returns the message history for debugging purposes.
        """
        provider_name = request.args.get("provider")

        def summarize_message(msg: Dict[str, Any]) -> Dict[str, Any]:
            """Summarize a message for display, truncating long content."""
            summary: Dict[str, Any] = {"role": msg.get("role", "unknown")}

            content = msg.get("content", "")
            if isinstance(content, str):
                summary["content"] = content[:500] + "..." if len(content) > 500 else content
            elif isinstance(content, list):
                summary["content"] = f"[{len(content)} content blocks]"
            else:
                summary["content"] = str(content)[:200]

            if "tool_calls" in msg:
                tool_calls = msg["tool_calls"]
                summary["tool_calls"] = [
                    {
                        "id": tc.get("id", "?"),
                        "name": tc.get("function", {}).get("name", "?"),
                        "args_preview": tc.get("function", {}).get("arguments", "")[:100],
                    }
                    for tc in tool_calls
                ]

            if "tool_call_id" in msg:
                summary["tool_call_id"] = msg["tool_call_id"]

            return summary

        result: Dict[str, Any] = {}

        # OpenAI APIs
        result["ai_api"] = {
            "model": str(app.ai_api.model),
            "message_count": len(app.ai_api.messages),
            "messages": [summarize_message(m) for m in app.ai_api.messages[-20:]],
        }

        result["responses_api"] = {
            "model": str(app.responses_api.model),
            "message_count": len(app.responses_api.messages),
            "messages": [summarize_message(m) for m in app.responses_api.messages[-20:]],
        }

        # Other providers
        for name, provider in app.providers.items():
            if provider_name and name != provider_name:
                continue
            result[name] = {
                "model": str(provider.model),
                "message_count": len(provider.messages),
                "messages": [summarize_message(m) for m in provider.messages[-20:]],
            }

        return AppManager.make_response(data=cast(JsonValue, result))

    @app.route("/api/debug/canvas-state-comparison", methods=["POST"])
    @require_auth
    def debug_canvas_state_comparison() -> ResponseReturnValue:
        """Development-only endpoint for full vs summary canvas-state comparison."""
        if AppManager.is_deployed():
            return AppManager.make_response(
                message="Not found",
                status="error",
                code=404,
            )

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return AppManager.make_response(
                message="Invalid request body",
                status="error",
                code=400,
            )

        canvas_state = payload.get("canvas_state")
        if not isinstance(canvas_state, dict):
            return AppManager.make_response(
                message="canvas_state must be an object",
                status="error",
                code=400,
            )

        comparison = compare_canvas_states(canvas_state)
        return AppManager.make_response(data=cast(JsonValue, comparison))

    @app.route("/")
    @require_auth
    def get_index() -> ResponseReturnValue:
        return render_template("index.html")

    @app.route("/save_workspace", methods=["POST"])
    @require_auth
    def save_workspace_route() -> ResponseReturnValue:
        """Save the current workspace state, with the chat transcript when one is sent."""
        try:
            data = request.get_json(silent=True)
            if not isinstance(data, dict):
                return AppManager.make_response(message="Invalid request body", status="error", code=400)

            state = data.get("state")
            name = data.get("name")
            chat = data.get("chat")

            if name is not None and not isinstance(name, str):
                return AppManager.make_response(message="Workspace name must be a string", status="error", code=400)
            if chat is not None and not isinstance(chat, dict):
                return AppManager.make_response(message="Workspace chat must be an object", status="error", code=400)

            success = app.workspace_manager.save_workspace(state, name, chat=chat)
            if success:
                return AppManager.make_response(message="Workspace saved successfully")
            else:
                return AppManager.make_response(message="Failed to save workspace", status="error", code=500)
        except Exception as e:
            return AppManager.make_response(message=str(e), status="error", code=500)

    @app.route("/send_message_stream", methods=["POST"])
    @require_auth
    def send_message_stream() -> ResponseReturnValue:
        """Stream AI response tokens for the provided message payload.

        Routes to appropriate API based on model type:
        - OpenAI reasoning models (GPT-6, GPT-5.6): Uses Responses API with reasoning streaming
        - Other models (OpenRouter, Anthropic, local): Use their provider's chat streaming

        Returns a newline-delimited JSON stream with events of shape:
        {"type":"reasoning","text":"..."}\n for reasoning tokens (reasoning models only)
        {"type":"activity"}\n now and then while the model writes reasoning or tool calls that are not shown
        {"type":"token","text":"..."}\n for incremental response tokens
        {"type":"final","ai_message":str,"ai_tool_calls":list,"finish_reason":str}\n at the end.
        """
        request_payload_raw: JsonValue = request.get_json(silent=True)
        if not isinstance(request_payload_raw, dict):
            return AppManager.make_response(
                message="Invalid request body",
                status="error",
                code=400,
            )
        request_payload: JsonObject = request_payload_raw

        message_raw = request_payload.get("message")
        if not isinstance(message_raw, str) or not message_raw:
            return AppManager.make_response(
                message="Message is required",
                status="error",
                code=400,
            )
        message: str = message_raw

        try:
            message_json_value: JsonValue = json.loads(message)
        except (json.JSONDecodeError, TypeError):
            return AppManager.make_response(
                message="Invalid message format",
                status="error",
                code=400,
            )

        if not isinstance(message_json_value, dict):
            return AppManager.make_response(
                message="Invalid message format",
                status="error",
                code=400,
            )
        message_json: JsonObject = message_json_value

        ai_model_raw = message_json.get("ai_model")
        ai_model = ai_model_raw if isinstance(ai_model_raw, str) else None

        # Extract attached images from the message JSON (not request_payload)
        attached_images_raw = message_json.get("attached_images")
        attached_images: Optional[List[str]] = None
        if isinstance(attached_images_raw, list):
            attached_images = [img for img in attached_images_raw if isinstance(img, str)]

        image_error = validate_attached_images(attached_images)
        if image_error is not None:
            return image_error
        snapshot_error = validate_canvas_snapshot(message_json.get("canvas_snapshot"))
        if snapshot_error is not None:
            return snapshot_error

        # Get the provider for this model and update all relevant APIs
        provider = get_active_provider(app, ai_model)
        model = provider.get_model()
        stream_api = app.responses_api if model.provider == PROVIDER_OPENAI and model.is_reasoning_model else provider

        # A new user message starts a new turn; a stop, a client timeout or a new conversation
        # abandons the turn's request: from then on nothing more of it is streamed, logged
        # or acted on, and the stream ends with an "abandoned" final event. Tool results of
        # a turn that already ended get only that event.
        tool_call_results_raw = message_json.get("tool_call_results")
        claimed = _claim_generation(stream_api, tool_call_results_raw, request_payload.get("turn"))
        if claimed is None:
            _logger.info("Dropped the tool results of a turn that was stopped or whose conversation was reset")
            return _abandoned_stream_response()
        generation: int = claimed
        turn = stream_api.turn_token_of(generation)

        app.log_manager.log_user_message(message)

        # Log action trace if present (sent as top-level field, not in prompt)
        action_trace_raw = request_payload.get("action_trace")
        if isinstance(action_trace_raw, dict):
            app.log_manager.log_action_trace(action_trace_raw)

        # Check for search_tools results and inject tools if found
        _inject_searched_tools(app, provider, tool_call_results_raw)

        # Store attached images in app context for API access
        app.current_attached_images = attached_images

        @stream_with_context
        def generate() -> Iterator[str]:
            def _yield_pending_logs() -> Iterator[str]:
                """Yield any pending log entries as stream events."""
                for log_entry in app.log_manager.get_pending_logs():
                    log_event: StreamEventDict = {"type": "log", **log_entry}
                    yield json.dumps(log_event) + "\n"

            in_flight.enter()
            stream: Any = None
            try:
                # Route to appropriate API based on model and provider. The prompt joins the
                # history now, before the turn event; the model is called when the stream is read.
                if stream_api is app.responses_api:
                    stream = app.responses_api.create_response_stream(message, generation=generation)
                else:
                    stream = provider.create_chat_completion_stream(message, generation=generation)
                # The client sends the turn back with a stop, so the stop only abandons this turn.
                yield json.dumps({"type": "turn", "turn": turn}) + "\n"

                for event in stream:
                    if isinstance(event, dict) and event.get("finish_reason") == "abandoned":
                        _record_response_metrics(app, event.get("metrics"), tool_call_results_raw)
                        yield json.dumps(ABANDONED_FINAL_EVENT) + "\n"
                        return
                    if stream_api.is_abandoned(generation):
                        _logger.info("Dropped the rest of a stream whose turn was stopped or conversation reset")
                        yield json.dumps(ABANDONED_FINAL_EVENT) + "\n"
                        return
                    # Yield any pending log events before each stream event
                    yield from _yield_pending_logs()

                    if isinstance(event, dict):
                        event_dict = cast(StreamEventDict, event)
                        if event_dict.get("type") == "final":
                            if event_dict.get("finish_reason") == "error":
                                # The provider reported it (a provider or network failure).
                                event_dict.setdefault("error_source", "provider")
                                _unload_tools_after_error(app, provider)
                            _record_response_metrics(app, event_dict.get("metrics"), tool_call_results_raw)
                            try:
                                app.log_manager.log_ai_response(str(event_dict.get("ai_message", "")))
                                tool_calls = event_dict.get("ai_tool_calls")
                                if isinstance(tool_calls, list):
                                    dict_tool_calls: List[Dict[str, Any]] = [
                                        cast(Dict[str, Any], call) for call in tool_calls if isinstance(call, dict)
                                    ]
                                    # Null strings as null, then intercept search_tools and filter other tool calls
                                    if dict_tool_calls:
                                        filtered_calls = _prepare_tool_calls(app, dict_tool_calls, provider)
                                        event_dict["ai_tool_calls"] = cast(JsonValue, filtered_calls)
                                        app.log_manager.log_ai_tool_calls(filtered_calls)
                            except Exception:
                                _logger.exception("Failed to log/filter final stream event")
                        yield json.dumps(event_dict) + "\n"
                    else:
                        yield json.dumps(event) + "\n"

                # Yield any remaining logs after stream completes
                yield from _yield_pending_logs()
                if stream_api.is_abandoned(generation):
                    # The provider stopped early without a final event: tell a client still waiting.
                    yield json.dumps(ABANDONED_FINAL_EVENT) + "\n"
            except Exception as exc:
                error_msg = f"Streaming exception: {exc}"
                _logger.error("%s", error_msg)
                app.log_manager.log_error(error_msg, source="routes")
                _unload_tools_after_error(app, provider)
                # Yield pending logs so client sees them before error
                yield from _yield_pending_logs()
                # Include error details in the payload for transparency
                error_payload: StreamEventDict = {
                    "type": "final",
                    "ai_message": f"Error: {exc}",
                    "ai_tool_calls": [],
                    "finish_reason": "error",
                    "error_details": str(exc),
                    # An exception the provider did not handle: an app bug, not the provider's failure.
                    "error_source": "server",
                }
                try:
                    yield json.dumps(error_payload) + "\n"
                except Exception:
                    fallback_error_msg = "Failed to send detailed error payload; falling back."
                    _logger.error("%s", fallback_error_msg)
                    app.log_manager.log_error(fallback_error_msg, source="routes")
                    fallback_payload: StreamEventDict = {
                        "type": "final",
                        "ai_message": "I encountered an error processing your request.",
                        "ai_tool_calls": [],
                        "finish_reason": "error",
                        "error_source": "server",
                    }
                    yield json.dumps(fallback_payload) + "\n"
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()  # the provider's own cleanup closes its model stream
                in_flight.leave()

        response = Response(generate(), mimetype="application/x-ndjson")
        # Headers to reduce buffering in some proxies
        response.headers["Cache-Control"] = "no-cache"
        response.headers["X-Accel-Buffering"] = "no"
        return response

    @app.route("/load_workspace", methods=["GET"])
    @require_auth
    def load_workspace_route() -> ResponseReturnValue:
        """Load a workspace state and its saved chat (``null`` when it has none).

        Loading has no effect on the AI conversation; the client restores it
        separately through ``/restore_conversation`` when the user loads a workspace.
        """
        try:
            name = request.args.get("name")
            record = app.workspace_manager.load_workspace_record(name)
            chat = cast(Optional[JsonValue], record.get("chat"))

            return AppManager.make_response(data={"state": record["state"], "chat": chat})
        except FileNotFoundError as e:
            return AppManager.make_response(message=str(e), status="error", code=404)
        except Exception as e:
            return AppManager.make_response(message=str(e), status="error", code=500)

    @app.route("/list_workspaces", methods=["GET"])
    @require_auth
    def list_workspaces_route() -> ResponseReturnValue:
        """List all saved workspaces."""
        try:
            workspaces = app.workspace_manager.list_workspaces()
            return AppManager.make_response(data=cast(JsonValue, workspaces))
        except Exception as e:
            return AppManager.make_response(message=str(e), status="error", code=500)

    @app.route("/delete_workspace", methods=["POST"])
    @require_auth
    def delete_workspace_route() -> ResponseReturnValue:
        """Delete a workspace.

        Requires POST with a JSON body: a JSON content type forces a CORS preflight,
        so other sites cannot trigger deletes with simple cross-site requests.
        """
        try:
            if not request.is_json:
                return AppManager.make_response(message="Expected a JSON request body", status="error", code=415)
            data = request.get_json(silent=True)
            name = data.get("name") if isinstance(data, dict) else None
            if not name or not isinstance(name, str):
                return AppManager.make_response(message="Workspace name is required", status="error", code=400)

            success = app.workspace_manager.delete_workspace(name)
            if success:
                return AppManager.make_response(message="Workspace deleted successfully")
            else:
                return AppManager.make_response(message="Failed to delete workspace", status="error", code=404)
        except Exception as e:
            return AppManager.make_response(message=str(e), status="error", code=500)

    @app.route("/new_conversation", methods=["POST"])
    @require_auth
    def new_conversation_route() -> ResponseReturnValue:
        """Reset the AI conversation history for a new session."""
        try:
            app.ai_api.reset_conversation()
            app.responses_api.reset_conversation()
            # Reset all cached providers
            for provider in app.providers.values():
                provider.reset_conversation()
            app.log_manager.log_new_session()
            return AppManager.make_response(message="New conversation started.")
        except Exception as e:
            return AppManager.make_response(message=str(e), status="error", code=500)

    @app.route("/restore_conversation", methods=["POST"])
    @require_auth
    def restore_conversation_route() -> ResponseReturnValue:
        """Replace the AI conversation history with one rebuilt from a saved chat.

        Expects a JSON body ``{"chat": <saved chat or null>, "ai_model": <optional id>}``.
        A null chat starts an empty conversation. Like ``/delete_workspace``, it needs a
        JSON content type so other sites cannot trigger it with simple cross-site requests.
        """
        try:
            if not request.is_json:
                return AppManager.make_response(message="Expected a JSON request body", status="error", code=415)
            data = request.get_json(silent=True)
            if not isinstance(data, dict):
                return AppManager.make_response(message="Invalid request body", status="error", code=400)
            model_id = data.get("ai_model")
            history = build_restored_history(sanitize_chat_record(data.get("chat")))
            for api in conversation_apis(app, model_id if isinstance(model_id, str) else None):
                api.restore_conversation(history)
            app.log_manager.log_new_session()
            return AppManager.make_response(
                message="Conversation restored.",
                data={"restored_turns": len(history)},
            )
        except Exception as e:
            return AppManager.make_response(message=str(e), status="error", code=500)

    @app.route("/save_partial_response", methods=["POST"])
    @require_auth
    def save_partial_response() -> ResponseReturnValue:
        """Save a partial AI response that was interrupted by the user."""
        try:
            request_payload = request.get_json(silent=True)
            if not isinstance(request_payload, dict):
                return AppManager.make_response(
                    message="Invalid request body",
                    status="error",
                    code=400,
                )

            partial_message = request_payload.get("partial_message", "")
            if not isinstance(partial_message, str):
                return AppManager.make_response(
                    message="Invalid partial message",
                    status="error",
                    code=400,
                )

            # A stop or client timeout sends the turn the server gave it: only that
            # provider's turn is abandoned, and only while it is still the current one,
            # so a stop that arrives after the next message cannot drop that message.
            turn = request_payload.get("turn")
            if isinstance(turn, str) and turn:
                abandoned = [api for api in _api_instances(app) if api.abandon_turn(turn, partial_message)]
                if abandoned:
                    return AppManager.make_response(message="Partial response saved.")
                return AppManager.make_response(message="The turn already ended; nothing to stop.")

            # Without a turn (the stop came before the server answered at all), notify all
            # APIs so each abandons its request in flight and keeps the partial text.
            # The base class skips appending empty text.
            for api in _api_instances(app):
                api.add_partial_assistant_message(partial_message)

            return AppManager.make_response(message="Partial response saved.")
        except Exception as e:
            return AppManager.make_response(message=str(e), status="error", code=500)

    def _process_ai_response(app: MatHudFlask, choice: Any) -> tuple[str, ToolCallList]:
        """Process the AI response choice and log the results.

        Args:
            app: The Flask application instance
            choice: The AI response choice object

        Returns:
            tuple: (ai_message, ai_tool_calls) - The processed message and tool calls
        """
        message_obj = getattr(choice, "message", None)
        message_content = getattr(message_obj, "content", "")
        ai_message = message_content if isinstance(message_content, str) else ""
        app.log_manager.log_ai_response(ai_message)

        raw_tool_calls = getattr(message_obj, "tool_calls", None)
        tool_calls: ToolCallList = []
        if raw_tool_calls:
            tool_calls = ToolCallProcessor.jsonify_tool_calls(raw_tool_calls)
            # Carry each call's id so the client can return per-call results.
            for processed, raw in zip(tool_calls, raw_tool_calls):
                cast(Dict[str, Any], processed)["id"] = getattr(raw, "id", None)
            app.log_manager.log_ai_tool_calls(tool_calls)
        else:
            app.log_manager.log_ai_tool_calls([])

        return ai_message, tool_calls

    @app.route("/send_message", methods=["POST"])
    @require_auth
    def send_message() -> ResponseReturnValue:
        request_payload = request.get_json(silent=True)
        if not isinstance(request_payload, dict):
            return AppManager.make_response(
                message="Invalid request body",
                status="error",
                code=400,
            )

        message = request_payload.get("message")
        if not isinstance(message, str) or not message:
            return AppManager.make_response(
                message="Message is required",
                status="error",
                code=400,
            )

        try:
            message_json_raw = json.loads(message)
        except (json.JSONDecodeError, TypeError):
            return AppManager.make_response(
                message="Invalid message format",
                status="error",
                code=400,
            )

        if not isinstance(message_json_raw, dict):
            return AppManager.make_response(
                message="Invalid message format",
                status="error",
                code=400,
            )

        ai_model_raw = message_json_raw.get("ai_model")
        ai_model = ai_model_raw if isinstance(ai_model_raw, str) else None

        # Extract attached images from the message JSON
        attached_images_raw = message_json_raw.get("attached_images")
        attached_images: Optional[List[str]] = None
        if isinstance(attached_images_raw, list):
            attached_images = [img for img in attached_images_raw if isinstance(img, str)]

        image_error = validate_attached_images(attached_images)
        if image_error is not None:
            return image_error
        snapshot_error = validate_canvas_snapshot(message_json_raw.get("canvas_snapshot"))
        if snapshot_error is not None:
            return snapshot_error

        # Get the provider for this model and update all relevant APIs
        provider = get_active_provider(app, ai_model)
        model = provider.get_model()
        request_api = app.responses_api if model.provider == PROVIDER_OPENAI and model.is_reasoning_model else provider
        tool_call_results_raw = message_json_raw.get("tool_call_results")
        claimed = _claim_generation(request_api, tool_call_results_raw, request_payload.get("turn"))
        if claimed is None:
            _logger.info("Dropped the tool results of a turn that was stopped or whose conversation was reset")
            return _abandoned_reply_response()
        generation: int = claimed
        turn = request_api.turn_token_of(generation)

        app.log_manager.log_user_message(message)

        # Log action trace if present (sent as top-level field, not in prompt)
        action_trace_raw_legacy = request_payload.get("action_trace")
        if isinstance(action_trace_raw_legacy, dict):
            app.log_manager.log_action_trace(action_trace_raw_legacy)

        # Check for search_tools results and inject tools if found
        _inject_searched_tools(app, provider, tool_call_results_raw)

        # Store attached images in app context for API access
        app.current_attached_images = attached_images
        in_flight.enter()
        try:
            # Route to appropriate API based on model and provider
            if request_api is app.responses_api:
                stream = app.responses_api.create_response_stream(message, generation=generation)
                final_event: Optional[StreamEventDict] = None
                for event in stream:
                    if isinstance(event, dict) and event.get("type") == "final":
                        final_event = cast(StreamEventDict, event)
                        break

                if request_api.is_abandoned(generation):
                    return _abandoned_reply_response()
                if final_event is None:
                    _unload_tools_after_error(app, provider)
                    return AppManager.make_response(
                        message="No final response event produced",
                        status="error",
                        code=500,
                    )

                ai_message = str(final_event.get("ai_message", ""))
                ai_tool_calls_raw = final_event.get("ai_tool_calls")
                ai_tool_calls: List[Dict[str, Any]] = (
                    [cast(Dict[str, Any], call) for call in ai_tool_calls_raw if isinstance(call, dict)]
                    if isinstance(ai_tool_calls_raw, list)
                    else []
                )
                # Null strings as null, then intercept search_tools and filter other tool calls
                if ai_tool_calls:
                    ai_tool_calls = _prepare_tool_calls(app, ai_tool_calls, provider)
                finish_reason = final_event.get("finish_reason")
                if finish_reason == "error":
                    _unload_tools_after_error(app, provider)

                app.log_manager.log_ai_response(ai_message)
                app.log_manager.log_ai_tool_calls(ai_tool_calls)
                reasoning_metrics = _record_response_metrics(app, final_event.get("metrics"), tool_call_results_raw)

                return AppManager.make_response(
                    data=cast(
                        JsonObject,
                        {
                            "ai_message": ai_message,
                            "ai_tool_calls": cast(JsonValue, ai_tool_calls),
                            "finish_reason": finish_reason,
                            "metrics": cast(JsonValue, reasoning_metrics),
                            "turn": turn,
                        },
                    )
                )

            # last_response_metrics lives on the shared provider instance, like its conversation
            # history, so it is only reliable while one request per provider runs at a time (the
            # single-user workbench case). The streaming path carries metrics on its final event.
            provider.last_response_metrics = None
            choice = provider.create_chat_completion(message, generation=generation)
            if request_api.is_abandoned(generation):
                return _abandoned_reply_response()
            ai_message, ai_tool_calls_processed = _process_ai_response(app, choice)
            ai_tool_calls = cast(List[Dict[str, Any]], ai_tool_calls_processed)
            # Null strings as null, then intercept search_tools and filter other tool calls
            if ai_tool_calls:
                ai_tool_calls = _prepare_tool_calls(app, ai_tool_calls, provider)
            finish_reason = getattr(choice, "finish_reason", None)
            if finish_reason == "error":
                _unload_tools_after_error(app, provider)
            completion_metrics = _record_response_metrics(
                app, getattr(provider, "last_response_metrics", None), tool_call_results_raw
            )

            return AppManager.make_response(
                data=cast(
                    JsonObject,
                    {
                        "ai_message": ai_message,
                        "ai_tool_calls": cast(JsonValue, ai_tool_calls),
                        "finish_reason": finish_reason,
                        "metrics": cast(JsonValue, completion_metrics),
                        "turn": turn,
                    },
                )
            )
        except Exception as exc:
            _unload_tools_after_error(app, provider)
            return AppManager.make_response(
                message=str(exc),
                status="error",
                code=500,
                data={"error_source": "server"},
            )
        finally:
            in_flight.leave()

    @app.route("/api/requests_in_flight", methods=["GET"])
    @require_auth
    def requests_in_flight_route() -> ResponseReturnValue:
        """How many model requests (/send_message, /send_message_stream) are still running.

        A stopped turn's request goes on until the model's reply arrives (or its next
        token, for the streaming providers, which then stop reading). The scenario
        harness waits for this to reach 0 before it starts the next turn, so a
        stopped request neither shares the model server with it nor skews its timing.
        """
        return AppManager.make_response(data={"requests_in_flight": in_flight.count})

    @app.route("/api/automation_settings", methods=["GET"])
    @require_auth
    def automation_settings_route() -> ResponseReturnValue:
        """The server's effective settings that bear on what an automated run may send.

        The CLI's desktop automation (``desktop prompt``, ``test scenarios
        --attach-desktop``) drives a server it did not start and cannot pin, so
        it reads these and refuses a paid provider unless tool searches stay
        local and OpenRouter does not retry (both would send requests its
        request cap cannot count).
        """
        from server.providers.openrouter_api import OpenRouterAPI, configured_max_retries
        from server.tool_search_service import configured_search_mode

        return AppManager.make_response(
            data={
                "tool_search_mode": configured_search_mode(),
                "openrouter_max_retries": configured_max_retries(OpenRouterAPI.MAX_RETRIES),
                "tool_exposure": get_configured_tool_mode(),
            }
        )

    @app.route("/search_tools", methods=["POST"])
    @require_auth
    def search_tools_route() -> ResponseReturnValue:
        """Search for tools matching a query description.

        Uses AI-powered semantic matching to find the most relevant tools
        for a given task description.

        Request body:
            query (str): Description of what the user wants to accomplish
            max_results (int, optional): Maximum number of tools to return (default: 5, max: 6)

        Returns:
            JSON response with the names of the matching tools
        """
        from server.tool_search_service import ToolSearchService

        request_payload = request.get_json(silent=True)
        if not isinstance(request_payload, dict):
            return AppManager.make_response(
                message="Invalid request body",
                status="error",
                code=400,
            )

        query = request_payload.get("query")
        if not isinstance(query, str) or not query.strip():
            return AppManager.make_response(
                message="Query is required",
                status="error",
                code=400,
            )

        max_results_raw = request_payload.get("max_results")
        max_results = DEFAULT_SEARCH_RESULTS
        if isinstance(max_results_raw, int):
            max_results = max_results_raw
        elif isinstance(max_results_raw, float):
            max_results = int(max_results_raw)

        # Get current model from request to use same provider for search
        ai_model_raw = request_payload.get("ai_model")
        ai_model = ai_model_raw if isinstance(ai_model_raw, str) else None

        try:
            # Use current provider's client/model if a local model is specified
            if ai_model:
                provider = get_provider_for_model(app, ai_model)
                service = ToolSearchService(
                    client=provider.client,
                    default_model=provider.get_model(),
                )
            else:
                service = ToolSearchService(client=app.ai_api.client)
            result = service.search_tools_formatted(
                query=query,
                max_results=max_results,
            )
            return AppManager.make_response(data=cast(JsonValue, result))
        except Exception as exc:
            return AppManager.make_response(
                message=str(exc),
                status="error",
                code=500,
            )

    @app.route("/api/cas", methods=["POST"])
    @require_auth
    def cas_route() -> ResponseReturnValue:
        """Run one SymPy computation for the CAS tools (server/sympy_cas.py).

        Request body:
            operation (str): limit, integrate, solve, solve_system, solve_inequality, simplify,
                expand, factor, derive, equivalent, taylor, apart or summation
            args (dict): the operation's arguments, all strings (or null for an absent bound)

        Returns:
            data {"result": ...} (null when SymPy has no answer; its numbers are text, so
            Brython's json.loads can read them), {"error": message} for an
            expression it refuses, {"timeout": true}, 503 when SymPy is not installed (the
            client then stops asking; its symbolic tools say so and its numeric ones still
            answer) or 502 when its worker did not answer.
        """
        from server.sympy_cas import MAX_EXPRESSION_LENGTH, MAX_SYSTEM_TEXT_LENGTH
        from server.sympy_engine import get_engine

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("operation"), str):
            return AppManager.make_response(message="Invalid request body", status="error", code=400)
        args = payload.get("args")
        if not isinstance(args, dict) or not all(isinstance(value, (str, type(None))) for value in args.values()):
            return AppManager.make_response(message="args must map names to strings", status="error", code=400)
        for name, value in args.items():
            limit = MAX_SYSTEM_TEXT_LENGTH if name == "equations" else MAX_EXPRESSION_LENGTH
            if value is not None and len(value) > limit:
                return AppManager.make_response(
                    message=f"The {name} argument is longer than {limit} characters", status="error", code=400
                )
        response = get_engine().compute(payload["operation"], cast(Dict[str, Optional[str]], args))
        if response.get("installed") is False:
            return AppManager.make_response(message="SymPy is not installed", status="error", code=503)
        if response.get("unavailable"):
            # A worker that crashed or did not start: this request falls back, later ones retry
            return AppManager.make_response(message="The SymPy worker did not answer", status="error", code=502)
        return AppManager.make_response(data=cast(JsonValue, response))

    @app.route("/api/tts", methods=["POST"])
    @require_auth
    def generate_tts() -> ResponseReturnValue:
        """Generate text-to-speech audio from text.

        Uses Kokoro-82M for local TTS generation.

        Request body:
            text (str): Text to convert to speech
            voice (str, optional): Voice ID (default: am_michael)

        Returns:
            audio/wav: WAV audio bytes on success
            JSON error response on failure
        """
        request_payload = request.get_json(silent=True)
        if not isinstance(request_payload, dict):
            return AppManager.make_response(
                message="Invalid request body",
                status="error",
                code=400,
            )

        text = request_payload.get("text")
        if not isinstance(text, str) or not text.strip():
            return AppManager.make_response(
                message="Text is required",
                status="error",
                code=400,
            )

        voice_raw = request_payload.get("voice")
        voice = voice_raw if isinstance(voice_raw, str) else None

        tts_manager = get_tts_manager()

        if not tts_manager.is_available():
            return AppManager.make_response(
                message='TTS service is not available. Kokoro is not installed or failed to load (see "Environment Setup" in README.md).',
                status="error",
                code=503,
            )

        # Use threaded version to allow Ctrl+C signal handling
        success, result = tts_manager.generate_speech_threaded(
            text=text,
            voice=voice,
        )

        if not success:
            return AppManager.make_response(
                message=str(result),
                status="error",
                code=500,
            )

        # Return WAV audio bytes
        return Response(
            result,
            mimetype="audio/wav",
            headers={
                "Content-Type": "audio/wav",
                "Content-Disposition": 'inline; filename="tts_output.wav"',
            },
        )

    @app.route("/api/tts/voices", methods=["GET"])
    @require_auth
    def get_tts_voices() -> ResponseReturnValue:
        """Get available TTS voices.

        Returns:
            JSON response with list of voice IDs
        """
        tts_manager = get_tts_manager()
        return AppManager.make_response(
            data=cast(
                JsonValue,
                {
                    "voices": tts_manager.get_voices(),
                    "default_voice": tts_manager.DEFAULT_VOICE,
                    "available": tts_manager.is_available(),
                },
            )
        )
