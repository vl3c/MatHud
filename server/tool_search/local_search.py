"""Local tool search: scores every tool by the words of the query, without an API call."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List

from server.functions_definitions import FunctionDefinition
from server.tool_search.categories import TOOL_CATEGORIES
from server.tool_search.destructive_tools import DESTRUCTIVE_QUERY_WORDS, DESTRUCTIVE_TOOL_PREFIXES
from server.tool_search.intents.rules import INTENT_RULES
from server.tool_search.intents.vocabulary import TEST_QUERY_WORDS
from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores
from server.tool_search.tool_index import (
    ALL_TOOL_NAMES,
    CATEGORY_KEYWORD_INDEX,
    TOOL_BY_NAME,
    TOOL_DESCRIPTION_INDEX,
    TOOL_NAME_INDEX,
)

# Local search leaves out matches scoring below this part of the leading match (generic verbs
# like "create" or "draw" give every create_*/draw_* tool a weak score that would otherwise
# fill the list).
RELATIVE_SCORE_CUTOFF = 0.3

# Action-verb to tool-name prefix mapping
_ACTION_VERB_MAP: Dict[str, str] = {
    "create": "create_",
    "draw": "draw_",
    "make": "create_",
    "add": "create_",
    "delete": "delete_",
    "remove": "delete_",
    "erase": "delete_",
    "update": "update_",
    "change": "update_",
    "modify": "update_",
    "edit": "update_",
    "construct": "construct_",
    "plot": "draw_",
    "slide": "translate_",
}


@dataclass(frozen=True)
class LocalMatches:
    """The tools found, best first, and the best score, which tells how sure the search is."""

    tools: List[FunctionDefinition]
    top_score: float


def search_locally(text: str, max_results: int) -> LocalMatches:
    """The tools that match a query best."""
    query = SearchQuery.parse(text)
    scores = score_tools(query)
    # Demoting destructive tools only reorders, so the best raw score is the confidence signal
    return LocalMatches(_leading_tools(query, scores, max_results), max(scores.values(), default=0.0))


def score_tools(query: SearchQuery) -> Scores:
    """Every matching tool's score: its name, category and description words, then the intent rules."""
    scores: Scores = defaultdict(float)
    if not query.tokens:
        return scores
    _score_full_names(query, scores)
    _score_categories(query, scores)
    _score_words(query, scores)
    _score_action_verbs(query, scores)
    for rule in INTENT_RULES:
        rule(query, scores)
    if not query.words & TEST_QUERY_WORDS:
        scores.pop("run_tests", None)
    return scores


def _score_full_names(query: SearchQuery, scores: Scores) -> None:
    """A tool named in full, with its underscores or as up to three words in a row; a one-word name
    counts both ways."""
    tokens = query.tokens
    for token in tokens:
        if token in ALL_TOOL_NAMES:
            scores[token] += 8.0
    for start in range(len(tokens)):
        for end in range(start + 1, min(start + 4, len(tokens) + 1)):
            candidate = "_".join(tokens[start:end])
            if candidate in ALL_TOOL_NAMES:
                scores[candidate] += 8.0


def _score_categories(query: SearchQuery, scores: Scores) -> None:
    """Every tool of a category one of whose keywords the query uses."""
    categories = {category for token in query.tokens for category in CATEGORY_KEYWORD_INDEX.get(token, [])}
    for category in categories:
        for name in TOOL_CATEGORIES[category]["tools"]:
            if name in ALL_TOOL_NAMES:
                scores[name] += 5.0


def _score_words(query: SearchQuery, scores: Scores) -> None:
    """Words of the query in a tool's name or description."""
    for token in query.tokens:
        for name in TOOL_NAME_INDEX.get(token, []):
            scores[name] += 3.0
        for name in TOOL_DESCRIPTION_INDEX.get(token, []):
            scores[name] += 1.0


def _score_action_verbs(query: SearchQuery, scores: Scores) -> None:
    """Tools whose name starts with the action the query asks for."""
    for token in query.tokens:
        prefix = _ACTION_VERB_MAP.get(token)
        if prefix:
            for name in ALL_TOOL_NAMES:
                if name.startswith(prefix):
                    scores[name] += 2.0


def _leading_tools(query: SearchQuery, scores: Scores, max_results: int) -> List[FunctionDefinition]:
    """The tools by score, then name; destructive tools come after every other match unless the
    query asks to delete, clear or reset something."""
    demote_destructive = not query.words & DESTRUCTIVE_QUERY_WORDS
    ranked = sorted(
        scores.items(),
        key=lambda item: (demote_destructive and item[0].startswith(DESTRUCTIVE_TOOL_PREFIXES), -item[1], item[0]),
    )
    # Relative to the leading match, so a demoted destructive tool's high score
    # does not cut the matches ranked ahead of it
    min_score = RELATIVE_SCORE_CUTOFF * ranked[0][1] if ranked else 0.0
    tools: List[FunctionDefinition] = []
    for name, score in ranked:
        if score <= 0 or len(tools) >= max_results:
            break
        # Demoted destructive tools follow lower scores, so keep scanning after a weak one
        if score >= min_score and name in TOOL_BY_NAME:
            tools.append(TOOL_BY_NAME[name])
    return tools
