"""Constructions, relations between objects, and polygons."""

from __future__ import annotations

import re

from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores

# -- Points that stay on a curve --
_POINT_CURVE = (
    r"(?:circles?|curves?|parabolas?|ellipses?|hyperbolas?|cardioids?|spirals?|functions?|segments?|arcs?|semicircles?"
    r"|vectors?|sides?|edges?|lines?|graph\s+of|graph\s+(?-i:[a-z])\b|circumference|perimeter|diameter|hypotenuse"
    r"|[cfgh]\d?\b|(?-i:[A-Z]{2})\b|y\s*=)"
)
# "on the circle", "along its longer side", "around c1"
_ON_CURVE = (
    r"\b(?:on|onto|along|around|round|over)\s+(?:(?:the|a|an|its|this|that|my|our|one|each)\s+)?"
    r"(?:(?!and\b|or\b|at\b|with\b)[\w'-]+\s+){0,2}?" + _POINT_CURVE
)
_A_POINT = r"\b(?:points?|dots?|(?-i:[A-Z])\d?)\b"
# "put a point P on the circle", "add a movable point to the parabola"
_PLACED_ON_CURVE_RE = re.compile(
    r"\b(?:put|place|add|create|draw|make|mark|show|attach|glue|constrain|fix|keep|pin|stick|bind|snap|take|pick|choose)\b"
    r"(?:\s+(?!from\b|through\b|with\b|between\b|to\b)[\w'-]+){0,4}?\s+"
    + _A_POINT
    + r"[^.;?,()]*?"
    + _ON_CURVE
    + r"|^\s*(?:a\s+|the\s+)?"
    + _A_POINT
    + r"\s+(?:(?-i:[A-Z])\d?\s+)?"
    + _ON_CURVE,
    re.IGNORECASE,
)
_ATTACHED_TO_CURVE_RE = re.compile(
    r"\b(?:attach|glue|constrain|pin|stick|bind|snap)\b[^.;?]*?" + _A_POINT + r"[^.;?]*?\bto\s+(?:the\s+)?"
    r"(?:\w+\s+)?" + _POINT_CURVE,
    re.IGNORECASE,
)
# "P moves along the parabola", "a point running around the circle", "slide P along AB"
_MOVES_ON_CURVE_RE = re.compile(
    _A_POINT + r"[^.;?]*?\b(?:mov|slid|travel|run|go|going|walk|rotat|orbit|revolv|circl|trac|glid|roll)\w*\s+"
    r"(?:(?:freely|slowly|back\s+and\s+forth|once)\s+)?"
    + _ON_CURVE
    + r"|\b(?:mov|slid|run|walk|rotat|animat|glid|drag)\w*\s+(?:(?:a|the|my)\s+)?"
    + _A_POINT
    + r"[^.;?]*?"
    r"\b(?:along|around|round)\s+(?:the\s+|a\s+|its\s+)?(?:\w+\s+){0,2}?" + _POINT_CURVE,
    re.IGNORECASE,
)
_MOVABLE_POINT_RE = re.compile(
    r"\b(?:movable|moveable|moving|sliding|draggable|gliding)\s+points?\b[^.;?]*?(?:"
    + _ON_CURVE
    + r"|\bto\s+(?:the\s+)?(?:\w+\s+)?"
    + _POINT_CURVE
    + r")",
    re.IGNORECASE,
)
# Points that something else finds, and points at given coordinates
_FOUND_POINT_WORDS = frozenset(
    {"highest", "lowest", "maximum", "minimum", "maxima", "minima", "turning", "inflection", "critical", "stationary"}
    | {"where", "intersection", "intersections", "intersect", "meet", "tangent", "tangents", "normal", "midpoint"}
    | {"perpendicular", "closest", "nearest", "is", "does", "which", "find", "label", "features", "roots", "zeros"}
    | {"delete", "remove", "scatter", "data", "translate", "distance", "length", "velocity", "speed", "area", "work"}
)


def boost_points_on_curves(query: SearchQuery, scores: Scores) -> None:
    """create_point_on_curve, only where a point is to be on a curve or to move along one: its name
    and description share their words with every tool for points or curves."""
    if "create_point_on_curve" in query.lower:
        return
    asked = any(
        pattern.search(query.raw)
        for pattern in (_PLACED_ON_CURVE_RE, _ATTACHED_TO_CURVE_RE, _MOVES_ON_CURVE_RE, _MOVABLE_POINT_RE)
    )
    words = set(re.findall(r"[a-z]+", query.lower))
    if not asked or words & _FOUND_POINT_WORDS:
        scores.pop("create_point_on_curve", None)
        return
    scores["create_point_on_curve"] += 14.0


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
        scores["update_polygon"] += 4.0
