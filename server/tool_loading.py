"""Loading tools as search_tools finds them, and filtering a reply's calls to the tools that are loaded."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, Dict, List, Optional, cast

from server.openai_api_base import OpenAIAPIBase
from server.retired_tools import RETIRED_DELETE_TOOLS
from server.tool_argument_validator import ToolArgumentValidator
from server.tool_search.service import DEFAULT_SEARCH_RESULTS

if TYPE_CHECKING:
    from server.app_manager import MatHudFlask

_logger = logging.getLogger(__name__)


def prepare_tool_calls(
    app: MatHudFlask,
    tool_calls: List[Dict[str, Any]],
    provider: Optional[OpenAIAPIBase] = None,
) -> List[Dict[str, Any]]:
    """A model reply's tool calls as the client gets them.

    Every route that hands a reply's tool calls to the client (streaming or not)
    comes here: the arguments are checked against the tools' schemas and put in the
    form the client expects (numbers sent as text, null spelled as a string, omitted
    optional arguments; see ``server/tool_argument_validator.py``), then
    ``search_tools`` is intercepted. The conversation history keeps the calls as the
    model sent them.
    """
    checked = ToolArgumentValidator.canonical_tool_calls(tool_calls)
    return _intercept_search_tools(app, checked, provider)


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
    from server.tool_search.service import ToolSearchService
    from server.conversation.tool_set import ESSENTIAL_TOOLS

    search_calls = _find_search_tools_calls(tool_calls)

    if not search_calls:
        return tool_calls  # No search_tools, return as-is

    active_provider = provider or app.ai_api
    if active_provider.tool_set.mode == "full":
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
        # replaces them (see ToolSet.load); this search's tools count once loaded.
        allowed_names = set(ESSENTIAL_TOOLS)
        allowed_names.update(active_provider.tool_set.loaded_names())

        # Inject tools into shared APIs and the active provider (if distinct).
        if result:
            app.ai_api.tool_set.load(result, include_essentials=True)
            app.responses_api.tool_set.load(result, include_essentials=True)
            if provider is not None and provider not in (app.ai_api, app.responses_api):
                provider.tool_set.load(result, include_essentials=True)
        allowed_names.update(active_provider.tool_set.loaded_names())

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
        message = _not_loaded_message(name)
        _logger.warning("Dropped call to tool '%s' that is not loaded by search_tools", name)
        tool_call_id = call.get("id")
        if not tool_call_id:
            active_provider.tool_results.write_at(position, len(tool_calls), message)
            continue
        for api in apis:
            api.tool_results.write_for_call(tool_call_id, message)


def _not_loaded_message(name: str) -> str:
    object_type = RETIRED_DELETE_TOOLS.get(name)
    if object_type is not None:
        return (
            f"Error: there is no tool '{name}'; use delete_object with the object's name and object_type "
            f"'{object_type}' (call search_tools first if it is not loaded)."
        )
    return f"Error: tool '{name}' is not loaded; call search_tools first to load it."


def inject_searched_tools(app: MatHudFlask, provider: OpenAIAPIBase, tool_call_results: Any) -> None:
    """Load the tools a ``search_tools`` call of the previous request found (see ``_maybe_inject_search_tools``)."""
    if isinstance(tool_call_results, str) and tool_call_results:
        _maybe_inject_search_tools(app.ai_api, tool_call_results)
        _maybe_inject_search_tools(app.responses_api, tool_call_results)
        # Also inject into the active provider if different
        if provider not in (app.ai_api, app.responses_api):
            _maybe_inject_search_tools(provider, tool_call_results)


def _maybe_inject_search_tools(api: OpenAIAPIBase, tool_call_results: str) -> None:
    """Inject tools if search_tools was called in the previous turn.

    Parses the tool_call_results JSON and looks for a search_tools result.
    If found, extracts the tools array and injects them into the API client.

    Args:
        api: The OpenAI API instance to inject tools into.
        tool_call_results: JSON string containing tool call results.
    """
    if api.tool_set.mode == "full":
        return  # Every tool is already loaded; injecting would shrink the set
    tools = _extract_injectable_tools(tool_call_results)
    if tools:
        api.tool_set.load(tools, include_essentials=True)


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
    from server.tool_search.tool_index import TOOL_BY_NAME

    tools: List[Dict[str, Any]] = []
    for entry in entries:
        tool = TOOL_BY_NAME.get(entry) if isinstance(entry, str) else None
        if tool is not None:
            tools.append(cast(Dict[str, Any], tool))
    return tools


def load_tool(app: MatHudFlask, provider: OpenAIAPIBase, name: str) -> None:
    """Load a tool that is sure to be needed, which saves the model a search for it."""
    apis = [app.ai_api, app.responses_api]
    if provider not in apis:
        apis.append(provider)
    for api in apis:
        if api.tool_set.mode != "full" and name not in api.tool_set.loaded_names():
            api.tool_set.load(_resolve_tool_names([name]))


def unload_tools_after_error(app: MatHudFlask, provider: Optional[OpenAIAPIBase]) -> None:
    """Unload the tools ``search_tools`` loaded once a request failed.

    Loaded tools otherwise stay for the whole conversation, so a tool the provider
    rejects (a schema it does not accept, for instance) would fail every later
    request; the next request starts from the default tools instead.
    """
    apis = [app.ai_api, app.responses_api]
    if provider is not None and provider not in apis:
        apis.append(provider)
    for api in apis:
        if api.tool_set.has_loaded:
            api.tool_set.unload()
