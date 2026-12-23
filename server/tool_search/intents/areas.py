"""Shading and measuring areas."""

from __future__ import annotations


from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores


def boost_areas(query: SearchQuery, scores: Scores) -> None:
    """The shading tools, and calculate_area."""
    if query.words & {"shade", "shading", "color", "fill", "highlight"}:
        scores["create_colored_area"] += 5.0
        scores["create_region_colored_area"] += 4.0
    if query.words & {"area"}:
        scores["calculate_area"] += 2.0
        scores["create_colored_area"] += 3.0
        scores["create_region_colored_area"] += 2.0
    if query.words & {"region", "between"}:
        scores["create_region_colored_area"] += 5.0
        scores["create_colored_area"] += 3.0
