"""Saved workspaces."""

from __future__ import annotations


from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores


def boost_workspaces(query: SearchQuery, scores: Scores) -> None:
    """Saving, loading, listing and deleting workspaces."""
    if query.words & {"workspace", "project", "session"}:
        for name in ("save_workspace", "load_workspace", "list_workspaces", "delete_workspace"):
            scores[name] += 4.0
    if query.words & {"save", "persist", "store"}:
        scores["save_workspace"] += 5.0
    if query.words & {"load", "open", "restore"}:
        scores["load_workspace"] += 5.0
    if query.words & {"list", "inventory", "available", "names"}:
        scores["list_workspaces"] += 5.0
