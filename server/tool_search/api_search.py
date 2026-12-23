"""What an AI-powered tool search sends to the model, and the word match it falls back to."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from server.ai_model import PROVIDER_LOCAL_AGENT, PROVIDER_OPENAI, AIModel
from server.tool_search.destructive_tools import fold_destructive_verbs
from server.tool_search.query import tokenize
from server.tool_search.tool_index import SEARCHABLE_TOOLS

_DELETE_WORDS = frozenset({"delete", "remove", "erase", "rid", "destroy", "clear", "wipe"})

TOOL_SELECTOR_PROMPT = """You are a tool selector. Given a user's description of what they want to accomplish, select the most relevant tools from the list below. Return ONLY a JSON array of tool names, ordered by relevance (most relevant first).

Available tools:
{tool_descriptions}

User query: "{query}"

Return a JSON array of up to {max_results} tool names. Example: ["create_circle", "create_point"]"""


def describe_tools() -> str:
    """One line per tool: its name and the start of its description. search_tools itself is left out."""
    lines: List[str] = []
    for tool in SEARCHABLE_TOOLS:
        function = tool["function"]
        description = function["description"]
        if len(description) > 150:
            description = description[:147] + "..."
        lines.append(f"- {function['name']}: {description}")
    return "\n".join(lines)


def build_search_request(model: AIModel, query: str, max_results: int) -> Dict[str, Any]:
    """The Chat Completions keyword arguments for an API search."""
    prompt = TOOL_SELECTOR_PROMPT.format(tool_descriptions=describe_tools(), query=query, max_results=max_results)
    request_kwargs: Dict[str, Any] = {
        "model": model.id,
        "messages": [{"role": "user", "content": prompt}],
    }
    if model.is_reasoning_model and model.provider == PROVIDER_OPENAI:
        # OpenAI reasoning models on Chat Completions reject temperature and
        # max_tokens; a plain name lookup needs no reasoning.
        request_kwargs["reasoning_effort"] = "none"
        request_kwargs["max_completion_tokens"] = 500
    else:
        request_kwargs["temperature"] = 0.0  # Deterministic for consistent results
        request_kwargs["max_tokens"] = 500
    if model.provider == PROVIDER_LOCAL_AGENT:
        # Same reasoning effort as LocalAgent's chat requests; without one a
        # reasoning model can spend the whole 500 tokens thinking.
        from server.providers.local.reasoning_effort import get_configured_reasoning_effort

        effort = get_configured_reasoning_effort()
        if effort is not None:
            request_kwargs["extra_body"] = {"chat_template_kwargs": {"reasoning_effort": effort}}
    return request_kwargs


def fallback_tool_names(query: str, max_results: int) -> List[str]:
    """The tools whose names and descriptions contain the query's words, when the model gave none."""
    query_tokens = tokenize(query)
    scored: List[Tuple[float, str]] = []
    for tool in SEARCHABLE_TOOLS:
        function = tool["function"]
        score = _word_match_score(query_tokens, function["name"], function["description"])
        if score > 0:
            scored.append((score, function["name"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [name for _, name in scored[:max_results]]


def _word_match_score(query_tokens: List[str], tool_name: str, description: str) -> float:
    """How well a tool's name and description match the words, with boosts for tools easily confused."""
    name_text = tool_name.lower().replace("_", " ")
    desc_text = description.lower()
    score = 0.0
    for token in query_tokens:
        if token == tool_name.lower():
            score += 8.0
        if token in name_text:
            score += 3.0
        if token in desc_text:
            score += 1.0
    # Intent boosts for common confusion clusters.
    if any(t in query_tokens for t in ("move", "shift", "translate")) and tool_name == "translate_object":
        score += 4.0
    if any(t in query_tokens for t in ("area", "shade", "region")) and tool_name in {
        "calculate_area",
        "create_colored_area",
        "create_region_colored_area",
    }:
        score += 2.0
    if any(t in query_tokens for t in ("distribution", "gaussian", "normal")) and tool_name == "plot_distribution":
        score += 4.0
    if (
        any(t in query_tokens for t in ("determinant", "eigenvalue", "matrix", "vector"))
        and tool_name == "evaluate_linear_algebra_expression"
    ):
        score += 4.0
    if any(t in query_tokens for t in ("undo", "redo", "history")) and tool_name in {"undo", "redo"}:
        score += 4.0
    deletes = "canvas" not in query_tokens and any(t in _DELETE_WORDS for t in fold_destructive_verbs(query_tokens))
    if deletes and tool_name == ("delete_workspace" if "workspace" in query_tokens else "delete_object"):
        score += 6.0
    return score
