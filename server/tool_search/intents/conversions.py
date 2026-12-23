"""Converting units and coordinates."""

from __future__ import annotations


from server.tool_search.intents.step_checker import EQUIVALENCE_WORDS
from server.tool_search.intents.polar_curves import names_polar_curve
from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores


def boost_conversions(query: SearchQuery, scores: Scores) -> None:
    """convert for units, convert_coordinates for polar and cartesian ones."""
    if query.words & ({"convert", "change"} | EQUIVALENCE_WORDS) and query.words & {
        "unit",
        "units",
        "temperature",
        "celsius",
        "fahrenheit",
        "miles",
        "km",
        "kilometers",
        "meters",
        "inches",
        "feet",
    }:
        scores["convert"] += 8.0
    if (
        query.words & {"convert", "change"}
        and query.words
        & {
            "polar",
            "cartesian",
            "coordinate",
            "coordinates",
            "rectangular",
        }
        and not names_polar_curve(query)
    ):
        scores["convert_coordinates"] += 8.0
