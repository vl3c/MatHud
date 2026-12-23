"""Constructions, relations between objects, and polygons."""

from __future__ import annotations


from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores


def boost_constructions(query: SearchQuery, scores: Scores) -> None:
    """Circles of a triangle, perpendiculars and midpoints."""
    if "inscribed" in query.words and query.words & {"circle"}:
        scores["construct_incircle"] += 10.0
    if "circumscribed" in query.words and query.words & {"circle"}:
        scores["construct_circumcircle"] += 10.0
    if query.words & {"perpendicular"}:
        # Question form ("are X and Y perpendicular?") → inspect, not construct
        is_question = (
            query.lower.endswith("?")
            or "each other" in query.lower
            or query.lower.lstrip().startswith("are ")
            or query.lower.lstrip().startswith("is ")
            or query.words & {"check", "verify", "whether"}
        )
        if is_question:
            scores["inspect_relation"] += 10.0
        else:
            scores["construct_perpendicular_bisector"] += 3.0
            scores["construct_perpendicular_from_point"] += 3.0
    if query.words & {"midpoint", "middle"}:
        scores["construct_midpoint"] += 6.0


def boost_relation_inspection(query: SearchQuery, scores: Scores) -> None:
    """inspect_relation."""
    if query.words & {"inspect", "relation", "relationship"}:
        scores["inspect_relation"] += 6.0


def boost_polygons(query: SearchQuery, scores: Scores) -> None:
    """The polygon tools, for each polygon's name."""
    if query.words & {"triangle", "quadrilateral", "pentagon", "hexagon", "rectangle", "square"}:
        scores["create_polygon"] += 4.0
        scores["delete_polygon"] += 4.0
        scores["update_polygon"] += 4.0
