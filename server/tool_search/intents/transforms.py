"""Moving, turning, mirroring and scaling objects."""

from __future__ import annotations


from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores


def boost_transforms(query: SearchQuery, scores: Scores) -> None:
    """Everyday words for the transformation tools."""
    if query.words & {"move", "shift", "translate", "slide"}:
        scores["translate_object"] += 6.0
    if query.words & {"turn", "spin", "rotate"}:
        scores["rotate_object"] += 6.0
    if query.words & {"reflect", "mirror", "flip"}:
        scores["reflect_object"] += 4.0
    if query.words & {"twice", "double", "bigger", "larger", "smaller", "big"}:
        scores["scale_object"] += 8.0
