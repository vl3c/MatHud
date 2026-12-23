"""The canvas itself: undo and redo, zoom, grid, labels, and deleting in casual words."""

from __future__ import annotations


from server.tool_search.tool_index import ALL_TOOL_NAMES
from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores


def boost_undo_and_redo(query: SearchQuery, scores: Scores) -> None:
    """undo and redo, also in casual words."""
    if "undo" in query.words:
        scores["undo"] += 8.0
    if "redo" in query.words:
        scores["redo"] += 8.0
    if query.words & {"oops", "revert"}:
        scores["undo"] += 8.0
    if "back" in query.words and "go" in query.words:
        scores["undo"] += 8.0


def boost_getting_rid_of(query: SearchQuery, scores: Scores) -> None:
    """ "get rid of" means delete."""
    if "rid" in query.words:
        # "get rid of" is a common idiom for delete
        for tool_name in ALL_TOOL_NAMES:
            if tool_name.startswith("delete_"):
                scores[tool_name] += 4.0
            # Penalize create_ tools when intent is clearly delete
            if tool_name.startswith("create_"):
                scores[tool_name] -= 6.0


def boost_canvas_tools(query: SearchQuery, scores: Scores) -> None:
    """zoom, reset, clear and the grid."""
    if query.words & {"zoom", "viewport", "pan", "reframe", "narrow", "window"}:
        scores["zoom"] += 6.0
    if "reset" in query.words and query.words & {"canvas", "zoom", "view", "default"}:
        scores["reset_canvas"] += 6.0
    if query.words & {"wipe", "clean", "fresh"}:
        scores["clear_canvas"] += 8.0
        scores["reset_canvas"] += 4.0
    if query.words & {"grid"}:
        scores["set_grid_visible"] += 6.0


def boost_labels_and_plot_deletion(query: SearchQuery, scores: Scores) -> None:
    """create_label, and delete_plot for "delete the plot"."""
    if query.words & {"text", "annotation", "note", "label", "annotate"}:
        scores["create_label"] += 5.0
    if query.words & {"delete"} and query.words & {"plot"}:
        scores["delete_plot"] += 6.0


def boost_coordinate_system(query: SearchQuery, scores: Scores) -> None:
    """Switching between polar and cartesian axes."""
    if query.words & {"polar", "cartesian"} and query.words & {"system", "mode", "switch"}:
        scores["set_coordinate_system"] += 6.0
