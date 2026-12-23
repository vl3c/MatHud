"""Indexes over the tool definitions: which tools a word of a query points to."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import DefaultDict, Dict, FrozenSet, List

from server.functions_definitions import FUNCTIONS, FunctionDefinition
from server.tool_search.categories import TOOL_CATEGORIES

# Tools to exclude from search results (meta-tools that shouldn't be recommended)
EXCLUDED_FROM_SEARCH = frozenset({"search_tools"})

TOOL_BY_NAME: Dict[str, FunctionDefinition] = {tool["function"]["name"]: tool for tool in FUNCTIONS}

SEARCHABLE_TOOLS: List[FunctionDefinition] = [
    tool for name, tool in TOOL_BY_NAME.items() if name not in EXCLUDED_FROM_SEARCH
]
ALL_TOOL_NAMES: FrozenSet[str] = frozenset(tool["function"]["name"] for tool in SEARCHABLE_TOOLS)

WordIndex = DefaultDict[str, List[str]]


def _index_tool_names() -> WordIndex:
    """Word -> the tools with that word in their name."""
    index: WordIndex = defaultdict(list)
    for tool in SEARCHABLE_TOOLS:
        name = tool["function"]["name"]
        for word in name.lower().split("_"):
            if len(word) > 1:
                index[word].append(name)
    return index


def _index_tool_descriptions() -> WordIndex:
    """Word -> the tools with that word in their description."""
    index: WordIndex = defaultdict(list)
    for tool in SEARCHABLE_TOOLS:
        function = tool["function"]
        for word in set(re.findall(r"[a-z0-9]+", function["description"].lower())):
            if len(word) > 1:
                index[word].append(function["name"])
    return index


def _index_category_keywords() -> WordIndex:
    """Keyword -> the categories it calls for."""
    index: WordIndex = defaultdict(list)
    for category, entry in TOOL_CATEGORIES.items():
        for keyword in entry["keywords"]:
            index[keyword.lower()].append(category)
    return index


TOOL_NAME_INDEX = _index_tool_names()
TOOL_DESCRIPTION_INDEX = _index_tool_descriptions()
CATEGORY_KEYWORD_INDEX = _index_category_keywords()
