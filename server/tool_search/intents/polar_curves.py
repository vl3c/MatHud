"""Polar curves r(θ)."""

from __future__ import annotations

import re

from server.tool_search.intents.vocabulary import PARAMETRIC_RE
from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores

# "when x < 0 what is |x|": a value asked under a condition on x
# Polar curves r(θ): their names, nouns that make "polar" a curve, the "r =" / "r(θ) =" / "r^2 ="
# that starts one, and words that make "r = ..., θ = ..." a point or a conversion instead
_POLAR_CURVE_NAMES = frozenset({"cardioid", "cardioids", "limacon", "limaçon", "lemniscate", "lemniscates"})
_POLAR_CURVE_NOUNS = frozenset(
    {"curve", "curves", "plot", "plots", "equation", "function", "functions", "rose", "spiral"}
)
POLAR_CURVE_RE = re.compile(r"(?:^|[^a-z0-9_])r\s*(?:\(\s*(?:θ|theta)\s*\))?\s*(?:\^\s*2\s*)?=(?!=)")
# r = f(θ) written out: θ right after a number, an operator, "(" or a trig function, or alone
# ("r = 2sin(3θ)", "r = 1 + cos θ", "r = θ"); not "r = 5 at angle θ = 30°"
_POLAR_EQUATION_RE = re.compile(
    r"(?:^|[^a-z0-9_])r\s*(?:\(\s*(?:θ|theta)\s*\))?\s*=(?!=)\s*"
    r"(?:(?:θ|theta)\b|[^,;=]*?(?:[0-9*+\-/^(]|\b(?:sin|cos|tan|sec|csc|cot))\s*(?:θ|theta)\b)"
)
_POLAR_NOT_CURVE_WORDS = frozenset({"point", "points", "convert", "conversion", "cartesian", "rectangular"})
# Shapes whose radius or angle a query may give as r and θ
_POLAR_SHAPE_WORDS = frozenset(
    {"vector", "vectors", "arc", "arcs", "segment", "segments", "magnitude", "radius", "sector", "angle", "angles"}
)
# Editing an existing polar curve, and drawing one
POLAR_EDIT_WORDS = frozenset(
    {"change", "update", "edit", "set", "recolor", "recolour", "extend", "range", "make", "color", "colour"}
    | {"red", "blue", "green", "orange", "purple", "black", "yellow", "pink", "gray", "grey", "brown"}
)
# Verbs that only edit: "update two cardioids", "change the polar plot"
POLAR_UPDATE_VERBS = frozenset({"update", "change", "edit", "modify", "recolor", "recolour", "extend"})
_POLAR_DRAW_WORDS = frozenset({"draw", "plot", "graph", "sketch", "create", "add", "show", "want"})
# The article right before the curve word (a few adjectives may come between) says whether
# the curve is new: "make a red cardioid at the origin", "one more rose"; or already drawn:
# "make the cardioid a different color"
_POLAR_CURVE_WORD = r"(?:cardioids?|lima[cç]ons?|lemniscates?|roses?|spirals?|polar|curves?)\b"
# A count reads as new curves only right before the curve word ("two cardioids", "3 red roses"),
# not as a range end ("set theta_max to 6 for the lemniscate")
_NEW_POLAR_CURVE_RE = re.compile(
    r"\b(?:a|an|another|more|new|second)\s+(?:[\w-]+\s+){0,3}?"
    + _POLAR_CURVE_WORD
    + r"|\b(?:two|three|four|five|[0-9]+)\s+(?:(?!for\b|on\b|to\b|from\b|in\b|pi\b)[\w-]+\s+){0,2}?"
    + _POLAR_CURVE_WORD
)
_EXISTING_POLAR_CURVE_RE = re.compile(
    r"\b(?:the|this|that|these|those|all|both|my|existing)\s+(?:[\w-]+\s+){0,2}?"
    + _POLAR_CURVE_WORD
    + r"|\b\w+_polar\b"
)
# "the polar curve", "polar functions": a curve, even next to the polar grid
_POLAR_CURVE_PHRASE_RE = re.compile(r"\bpolar\s+(?:curves?|functions?|equations?|plots?)\b")


def names_polar_curve(query: SearchQuery) -> bool:
    """Whether a query is about a polar curve r(θ), not a polar point, grid or conversion.

    "Plot r = 1 + cos(θ)", "the cardioid", "polar curve f_polar", "the rose curve" are;
    "the point with r = 2 and θ = π/3", "convert (r=5, theta=0.9) to cartesian", "switch
    to a polar grid and plot y = sin(x)", "plot (2, π/3) in polar coordinates" and "a
    vector with magnitude r = 5 at θ = 30°" are not.
    """
    if query.words & _POLAR_NOT_CURVE_WORDS:
        return False
    if query.words & {"parametric", "parametrically"} or PARAMETRIC_RE.search(query.lower):
        # "a cardioid using x(t) = ..., y(t) = ...": a parametric curve
        return False
    equation = bool(POLAR_CURVE_RE.search(query.lower)) and ("θ" in query.lower or "theta" in query.words)
    if _POLAR_EQUATION_RE.search(query.lower):
        # "plot r = 2sin(3θ) and measure the angle between two petals": the curve is given
        return True
    if query.words & _POLAR_SHAPE_WORDS:
        return False
    # A named curve is a curve on any grid: "plot a cardioid on a polar grid"
    names_curve = query.words & _POLAR_CURVE_NAMES or "limaçon" in query.lower
    if names_curve or any(token.endswith("_polar") for token in query.words):
        return True
    if "rose" in query.words and query.words & {"curve", "petal", "petals", "polar"}:
        return True
    if _POLAR_CURVE_PHRASE_RE.search(query.lower):
        return True
    if query.words & {"grid", "coordinates"} and not equation:
        # The polar grid, or a point in polar coordinates, unless an r(θ) is given
        return False
    if "polar" in query.words and query.words & _POLAR_CURVE_NOUNS:
        return True
    return equation


def _names_new_polar_curve(query: SearchQuery) -> bool:
    """Whether the query asks for a new curve ("make a cardioid"), not one already drawn."""
    new = _NEW_POLAR_CURVE_RE.search(query.lower)
    if new is None:
        return False
    existing = _EXISTING_POLAR_CURVE_RE.search(query.lower)
    # "make the cardioid a red curve" names the drawn one first
    return existing is None or new.start() < existing.start()


def boost_polar_curves(query: SearchQuery, scores: Scores) -> None:
    """Drawing, editing or deleting a polar curve."""
    polar_curve = names_polar_curve(query)
    if polar_curve:
        if query.words & {"delete", "remove", "erase"}:
            scores["delete_polar_function"] += 8.0
        elif query.words & POLAR_UPDATE_VERBS and not POLAR_CURVE_RE.search(query.lower):
            # "update two cardioids", "change the polar plot to red": the verb says edit
            scores["update_polar_function"] += 8.0
            if query.words & _POLAR_DRAW_WORDS:
                scores["draw_polar_function"] += 4.0
        elif (query.words & POLAR_EDIT_WORDS) and not (
            query.words & _POLAR_DRAW_WORDS or POLAR_CURVE_RE.search(query.lower) or _names_new_polar_curve(query)
        ):
            # "make the cardioid blue", "set θ_max of f_polar to 4π"; not "draw it in red"
            # or "make a cardioid" (a new curve)
            scores["update_polar_function"] += 8.0
        else:
            scores["draw_polar_function"] += 8.0
    elif "polar" in query.words and query.words & {"point", "points", "grid", "coordinate", "coordinates"}:
        # "the point with polar coordinates r = 2, θ = π/3", "plot (2, π/3) in polar
        # coordinates", "a polar grid": a point or the grid, not a curve
        scores["draw_polar_function"] -= 6.0
        if not query.words & POLAR_EDIT_WORDS:
            scores["update_polar_function"] -= 6.0
    parametric_words = query.words & {"parametric", "parametrically"}
    if not polar_curve and (parametric_words or PARAMETRIC_RE.search(query.lower)):
        # "plot a cardioid using x(t) = ..., y(t) = ...": the curve is named, but given
        # parametrically
        scores["draw_polar_function"] -= 6.0
