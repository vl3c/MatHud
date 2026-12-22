"""Which tools the model can call: every tool, or search_tools with the ones it has loaded."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import List, Literal, Optional

from server.functions_definitions import FUNCTIONS, FunctionDefinition

_logger = logging.getLogger("mathud")

# Tool mode type
ToolMode = Literal["full", "search"]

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


class ToolSet:
    """The tools of one provider: ``tools`` is what its next request sends."""

    def __init__(self, mode: ToolMode, custom_tools: Optional[Sequence[FunctionDefinition]] = None) -> None:
        self._mode: ToolMode = mode
        self._custom_tools = custom_tools
        self._searched = False  # whether search_tools loaded the current tools
        self._loaded: List[FunctionDefinition] = []  # the tools search_tools loaded, in load order
        self.tools: Sequence[FunctionDefinition] = self._default_tools()

    def _default_tools(self) -> Sequence[FunctionDefinition]:
        """The tools before any search: the custom ones, or those of the mode."""
        if self._custom_tools is not None:
            return list(self._custom_tools)
        if self._mode == "search":
            return SEARCH_MODE_TOOLS
        return list(FUNCTIONS)

    @property
    def mode(self) -> ToolMode:
        """ "full" (every tool) or "search" (search_tools, the essentials and what searches load)."""
        return self._mode

    @property
    def is_search_first(self) -> bool:
        """Whether the model must find most tools through search_tools."""
        return self._mode == "search" and self._custom_tools is None

    def set_mode(self, mode: ToolMode) -> bool:
        """Set the mode; returns whether that changed the tools."""
        if mode not in ("full", "search"):
            raise ValueError(f"Invalid tool mode: {mode}. Must be 'full' or 'search'.")
        if self._mode == mode:
            return False
        self._mode = mode
        if self._custom_tools is not None:
            return False
        self._searched = False
        self._loaded = []
        self.tools = self._default_tools()
        msg = f"Tool mode changed to: {mode} ({len(self.tools)} tools available)"
        print(msg)
        _logger.info(msg)
        return True

    def load(self, tools: Sequence[FunctionDefinition], include_essentials: bool = True) -> None:
        """Load tools found by ``search_tools`` for the rest of the conversation.

        Loaded tools accumulate: those already loaded keep their place and new ones
        are appended, so the tool list, which every request sends ahead of the
        history, changes only when a search finds a new tool and the provider's
        prompt cache stays valid across turns. When the new tools would pass
        ``MAX_LOADED_TOOLS``, only they stay loaded: unloading any tool changes the
        list from that tool on, which costs the cache as much as starting over, and
        starting over leaves room for the next searches. ``unload`` (a new
        conversation) unloads all.

        Args:
            tools: List of tool definitions to make available.
            include_essentials: If True, the essential tools (search_tools, undo, redo,
                get_current_canvas_state) lead the list.
        """
        if not tools:
            _logger.debug("No tools to load, ignoring")
            return

        loaded = self._merge(self._loaded, tools, include_essentials)
        if len(loaded) > MAX_LOADED_TOOLS:
            loaded = self._merge([], tools, include_essentials)[:MAX_LOADED_TOOLS]

        changed = not self._searched or [_tool_name(t) for t in loaded] != self.loaded_names()
        self._loaded = loaded
        self._searched = True
        essentials = list(SEARCH_MODE_TOOLS) if include_essentials else []
        self.tools = essentials + loaded
        if changed:
            msg = f"Loaded tools: {len(self.tools)} available (essentials={'included' if include_essentials else 'excluded'})"
            _logger.info(msg)

    @staticmethod
    def _merge(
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

    def unload(self) -> None:
        """Unload the tools searches loaded, leaving the default tools (does nothing when none were)."""
        if self._searched:
            self._searched = False
            self._loaded = []
            self.tools = self._default_tools()
            _logger.info(f"Tools reset to {self._mode} mode ({len(self.tools)} tools)")

    def loaded_names(self) -> List[str]:
        """Names of the tools ``search_tools`` has loaded, in load order."""
        return [_tool_name(tool) for tool in self._loaded]

    @property
    def has_loaded(self) -> bool:
        """Whether a search loaded tools since the conversation started."""
        return self._searched
