"""Constructions, relations between objects, and polygons."""

from __future__ import annotations

import re

from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores

# -- Points that stay on a curve --
_POINT_CURVE = (
    r"(?:(?:semi|unit\s+)?circles?|curves?|parabolas?|ellipses?|hyperbolas?|cardioids?|spirals?|functions?|segments?"
    r"|arcs?|vectors?|sides?|edges?|lines?|graph\s+of|graph\s+(?-i:[a-z])\b|circumference|perimeter|diameter"
    r"|hypotenuse|[cfgh]\d?\b|(?-i:[A-Z]{2})\b|y\s*=)"
)
_ARTICLE = r"(?:(?:the|a|an|its|this|that|my|our|one|each)\s+)?"
# "on the circle", "along its longer side", "around c1"
_ON_CURVE = (
    r"\b(?:on|onto|along|around|round|over)\s+" + _ARTICLE + r"(?:(?!and\b|or\b|at\b|with\b)[\w'-]+\s+){0,2}?"
) + _POINT_CURVE
# "at angle a", "at t = 0.5", "at 30 degrees", said between the point and its curve
_AT_A_PLACE = r"\s+(?:at|with)\s+(?:(?!at\b|on\b)[^\s;?,]+\s+){1,5}?(?=on\b)"
_POINT_NAME = r"(?-i:[A-Z])\d?"
_A_POINT = rf"\b(?:points?|dots?|gliders?|{_POINT_NAME})\b"
_POINT_NAMES = rf"(?:\s+{_POINT_NAME}(?:\s*(?:,|and|,\s*and)\s*{_POINT_NAME})*\b)?"
_MOVING = (
    r"(?:mov|slid|travel|run|go|walk|rotat|orbit|revolv|circl|trac|glid|roll|driv)"
    r"(?:e|es|s|ing|ning|ving|ling|ding)?\b(?:\s+(?:freely|slowly|back\s+and\s+forth|once))?"
)
_POINT_ON_CURVE_RE = re.compile(
    "|".join(
        (
            # "put a point P on the circle", "construct points A, B and C on c1"
            r"\b(?:put|place|position|add|create|draw|plot|make|mark|show|construct|define|have|set|let|attach|glue"
            r"|constrain|fix|keep|pin|stick|bind|snap|take|pick|choose|need|want|another|new)\b"
            r"(?:\s+(?!from\b|through\b|with\b|between\b|to\b|at\b|angle\b)[\w'-]+){0,4}?\s+"
            + _A_POINT
            + _POINT_NAMES
            + rf"(?:[^.;?,()]*?|{_AT_A_PLACE})"
            + _ON_CURVE,
            # "draw a point at x = 2 on the graph"
            _A_POINT + r"\s+(?:at|with)\s+(?:x|t)\s*=\s*[^\s,;?]+\s+on\s+the\s+graph\b",
            # "a point P on the circle", "P is a point on the circle", "Q lies on c1"
            r"^\s*"
            + _ARTICLE
            + r"(?:\w+\s+)?"
            + _A_POINT
            + _POINT_NAMES
            + rf"(?:{_AT_A_PLACE}|\s+)"
            + r"(?:(?:is|be|lies|lie|sits|stays|should\s+(?:be|lie|stay)|must\s+(?:be|lie|stay)|constrained|fixed)\s+(?:always\s+)?)?"
            r"(?:(?:a|some|any)\s+(?:\w+\s+)?point\s+)?(?:" + _ON_CURVE + r"|to\s+" + _ARTICLE + _POINT_CURVE + ")",
            # "a triangle ABP where P is a point on the circle"
            r"\b" + _POINT_NAME + r"\s+(?:is|be|being)\s+(?:a|some|any)\s+(?:\w+\s+)?point\s+" + _ON_CURVE,
            # "attach P to the circle", "add a sliding point to the graph of f"
            r"\b(?:attach|glue|constrain|pin|stick|bind|snap|(?:movable|moveable|moving|sliding|draggable|gliding)\s+point)\b"
            r"[^.;?]*?\bto\s+" + _ARTICLE + r"(?:\w+\s+)?" + _POINT_CURVE,
            # "P moves along the parabola", "a point running around the circle"
            _A_POINT + r"[^.;?]*?\b" + _MOVING + r"\s+" + _ON_CURVE,
            # "a point tracing out the cardioid"
            _A_POINT + r"\s+(?:that\s+|which\s+)?trac(?:es|ing)\s+(?:out\s+)?" + _ARTICLE + _POINT_CURVE,
            # "slide P along AB", "animate a point around the circle"
            r"\b(?:"
            + _MOVING
            + r"|animat\w*|drag\w*)\s+"
            + _ARTICLE
            + _A_POINT
            + r"[^.;?]*?\b(?:along|around|round)\s+"
            + _ARTICLE
            + r"(?:\w+\s+){0,2}?"
            + _POINT_CURVE,
        )
    ),
    re.IGNORECASE,
)
# A question about points, not a request for one
_QUESTION_RE = re.compile(
    r"^\s*(?:please\s+)?(?:is|are|does|do|which|what|where|when|how|why|find|check|verify|test|calculate|compute"
    r"|determine|measure|evaluate|take|get|tell)\b(?!\s+(?:a|any|some)\s+(?:random\s+|arbitrary\s+)?point\b)",
    re.IGNORECASE,
)
# Said before the point: something else finds it, or it is only where something else is
_FOUND_POINT_WORDS = frozenset(
    {"highest", "lowest", "maximum", "minimum", "maxima", "minima", "turning", "inflection", "critical", "stationary"}
    | {
        "intersection",
        "intersections",
        "tangent",
        "tangents",
        "normal",
        "midpoint",
        "middle",
        "perpendicular",
        "vertex",
    }
    | {"closest", "nearest", "label", "features", "roots", "zeros", "data", "scatter", "best", "translate", "angle"}
    | {"delete", "remove", "distance", "length", "velocity", "speed", "work", "colour", "color", "rename", "reflect"}
)
# "the points on f where it is steepest", but not "the point on f where x = 2" or "where P moves"
_CONDITION_RE = re.compile(
    r"\bwhere\s+(?!(?:x|t|θ|theta|the\s+angle)\s*(?:=|is\b|equals\b)|(?-i:[A-Z])\s+(?:is|moves|slides|runs|travels)\b)",
    re.IGNORECASE,
)
# "A, B and C on a line": collinear, on no line that is there
_COLLINEAR_RE = re.compile(
    r"\b(?:points|(?-i:[A-Z])(?:,|\s+and)\s.*)\bon\s+(?:a|one|the\s+same)\s+(?:straight\s+)?line\b", re.IGNORECASE
)

# -- The path of a point --
_THE_POINT = (
    r"(?:(?:the\s+|a\s+|this\s+)?(?:\w+(?:['’]s)?\s+)?(?:point|tip|midpoint|cent(?:er|re)|vertex|corner|foot|intersection|orthocent(?:er|re)"
    rf"|centroid|circumcent(?:er|re)|incent(?:er|re)|end)\b(?:\s+{_POINT_NAME}\b)?|{_POINT_NAME}\b)"
)
# "the circumcentre of triangle ABP"
_THE_POINT_OF_SOMETHING = rf"{_THE_POINT}(?:\s+of\s+(?:\S+\s+){{1,4}}?|\s+)"
# "as P moves along the circle", "when the slider a changes"
_WHILE_IT_MOVES = r"\b(?:as|when|while|if|for)\s+[^.;?]*?\b(?:mov|var(?:y|ie)|chang|run|slid|go|travel|rotat|turn|roll|walk|animat)\w*"
_A_PATH = r"(?:path|trail|trajectory|track|curve|shape|figure)"
_A_POINTS_PATH = r"(?:path|trace|trail|trajectory|movement|motion|locus)"
_LOCUS_RE = re.compile(
    "|".join(
        (
            r"\bloc(?:us|i)\b",
            # "the path of M", "M's path"
            rf"\b(?:path|trail|trajectory|track)\s+(?:of|for)\s+{_THE_POINT}(?!\s+(?:from|to)\b)",
            rf"\b(?:draw|show|plot|turn\s+on|switch\s+on|display|visuali[sz]e|sketch)\s+(?:the\s+|a\s+)?trace\s+(?:of|for)\s+{_THE_POINT}",
            rf"\b{_THE_POINT}['’]s\s+{_A_POINTS_PATH}\b",
            # "what path does M follow when a changes", "where does M go when P moves"
            rf"\b(?:path|trace|trail|trajectory|positions?)\s+(?:of\s+)?(?:(?:does|do|will|would)\s+)?{_THE_POINT}[^.;?]*?"
            + _WHILE_IT_MOVES,
            rf"\bwhere\s+(?:does|will|would)\s+{_THE_POINT}\s+(?:go|move|travel|run)\b[^.;?]*?" + _WHILE_IT_MOVES,
            rf"\bhow\s+(?:does|will|would)\s+{_THE_POINT_OF_SOMETHING}(?:move|travel|run)\s+(?:as|when|while)\b[^.;?]*?"
            r"\b(?:mov|var(?:y|ie)|run|slid|travel)\w*",
            # "the curve traced by M", "the curve that M describes", "what M traces", "M traces a curve"
            rf"\btraced\s+(?:out\s+)?by\s+{_THE_POINT}",
            rf"\b{_A_PATH}\s+(?:(?:that\s+)?is\s+)?(?:described|drawn|followed|left|made|taken)\s+by\s+{_THE_POINT}"
            r"(?!\s*,|\s+and\b)",  # "the figure made by A, B and C"
            rf"\b{_A_PATH}\s+(?:(?:that|which|does|do|will|would)\s+)?{_THE_POINT_OF_SOMETHING}"
            r"(?:trac|describ|draw|follow|leav|tak|mak|sketch)\w*",
            rf"\b(?:what|which)\s+{_A_PATH}\s+(?:do|will|would)\s+(?:I|we|you)\s+get\s+(?:as|when|while|if)\s+{_THE_POINT}\s+"
            r"(?:mov|go|run|slid|travel)",
            rf"\bwhat\s+(?:does\s+)?{_THE_POINT_OF_SOMETHING}(?:trac|describ)\w*",
            rf"\b{_THE_POINT_OF_SOMETHING}(?:traces|describes)\s+(?:out\s+)?(?:an?|the|some)\b",
            # "trace M", "and trace the path of point M", "turn on the trace of M"
            r"(?:^|[.,;:]|\b(?:and|then|now|please|to|you|by))\s*trac(?:e|ing)\s+(?:out\s+)?"
            rf"(?:(?:the\s+)?(?:{_A_POINTS_PATH}|curve)\s+of\s+)?{_THE_POINT}(?!\s+of\s+(?:the\s+)?matri|\s+(?:to|and|with)\b)",
            # "turn trace on for P", "enable tracing of P"
            r"\b(?:turn|switch)\s+(?:the\s+)?(?:trace|tracing)\s+on\b|\benable\s+(?:the\s+)?(?:trace|tracing)\b",
            r"\bleav(?:es?|ing)\s+a\s+(?:trail|trace)\b",
        )
    ),
    re.IGNORECASE,
)
# "the locus of points equidistant from A and B": given by a condition, not by a point that moves
_BY_A_CONDITION_RE = re.compile(
    r"\b(?:equidistant|such\s+that|satisf\w*|whose|same\s+distance|equation|loc(?:us|i)\s+of\s+(?:all\s+)?(?:the\s+)?points)\b"
    rf"(?!\s+{_POINT_NAME}\b)|[=<>|]",
    re.IGNORECASE,
)
# The path is there already, or it is one of another kind
_NO_LOCUS_WORDS = frozenset(
    {"delete", "remove", "hide", "erase", "shortest", "projectile", "matrix", "length", "distance", "speed", "velocity"}
    | {"edges", "nodes", "vertices", "graph", "circuit", "area", "recolor", "colour", "color", "rename"}
)
_LOCUS_WORDS = frozenset(
    {"locus", "loci", "path", "paths", "trace", "traces", "traced", "tracing", "trail", "trajectory"}
)
# Enough to come after the tools that fit better
_A_LOCUS_PERHAPS = 1.5


def boost_locus(query: SearchQuery, scores: Scores) -> None:
    """trace_locus, only where a point's path is asked for: a point, moving and drawing are words of many tools."""
    if "trace_locus" in query.lower:
        return
    words = set(re.findall(r"[a-z]+", query.lower))
    is_another_path = bool(words & _NO_LOCUS_WORDS)
    is_made_by_moving = "construct" in words or re.search(_WHILE_IT_MOVES, query.lower)
    is_by_a_condition = _BY_A_CONDITION_RE.search(query.raw) and not is_made_by_moving
    if _LOCUS_RE.search(query.raw) and not is_another_path and not is_by_a_condition:
        scores["trace_locus"] += 18.0
    elif words & _LOCUS_WORDS and not is_another_path and not is_by_a_condition:
        scores["trace_locus"] = min(scores["trace_locus"], _A_LOCUS_PERHAPS)
    else:
        scores.pop("trace_locus", None)


def boost_points_on_curves(query: SearchQuery, scores: Scores) -> None:
    """create_point_on_curve, only where a point is to be on a curve or to move along one: its name
    and description share their words with every tool for points or curves."""
    if "create_point_on_curve" in query.lower:
        return
    asked = _POINT_ON_CURVE_RE.search(query.raw)
    others = (_QUESTION_RE, _CONDITION_RE, _COLLINEAR_RE)
    if asked is not None and not any(pattern.search(query.raw) for pattern in others):
        said = re.sub(r"\b(?:at|with)\s+(?:an\s+|the\s+)?angle\b", "", query.lower[: asked.end()])
        before = set(re.findall(r"[a-z]+", said))
        if not before & _FOUND_POINT_WORDS:
            scores["create_point_on_curve"] += 14.0
            return
    scores.pop("create_point_on_curve", None)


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


# "is AB parallel to CD", "check whether ...", but not "draw ..." or "how do I ..."
_A_CHECK_RE = re.compile(
    r"(?:^|[.;:!?]\s)\W*(?:(?:please|now|and|so|then|but)\s+)*(?:(?:can|could)\s+you\s+)?"
    r"(?:is|are|do|does|will|would|check|verify|test|prove|confirm|show\s+that|find\s+out|tell\s+me|determine)\b"
    r"|\b(?:whether|coincidence)\b|,\s*(?:is|are|do|does|will)\b",
    re.IGNORECASE,
)
_A_RELATION_RE = re.compile(
    r"\b(?:parallel|perpendicular|collinear|concurrent|concyclic|congruent|tangent|equidistant|midsegment)\b"
    r"|\b(?:triangles?|rectangles?)\b.*\bsimilar\b|\bequal(?:ly)?\s+(?:in\s+length|long)\b"
    r"|\b(?:meet|intersect|cross|pass|go)\w*\b.*\b(?:(?:at|in|through)\s+(?:one|a|the)\s+(?:same\s+|single\s+|common\s+)?point|\w*cent(?:er|re)|centroid)\b"
    r"|\bbisects?\s+each\s+other\b"
    r"|\b(?:on|lie\s+on)\s+(?:one|the\s+same|a\s+common|a\s+single)\s+(?:straight\s+)?(?:line|circle)\b",
    re.IGNORECASE,
)
# Asked of any figure, these are relations too: "will P stay on the circle whatever I do"
_ON_OR_UPRIGHT_RE = re.compile(
    r"\bright\s+angles?\b|\bon\s+(?:the\s+|its\s+)?(?:circle|circumcircle|line|segment|ellipse)\b", re.IGNORECASE
)
_WHATEVER_THE_FIGURE = (
    r"(?:always|in\s+general|no\s+matter|regardless|whatever|coincidence|by\s+chance|theorem"
    r"|(?:any|every|all)\s+(?:\w+\s+)?(?:triangles?|quadrilaterals?|positions?|points?|circles?|places?|cases?))\b"
)
# "does this hold in general", "is that true for every triangle", "is it a coincidence"
_IT_HOLDS_RE = re.compile(
    r"\b(?:this|that|it|relation|relationship)\b[^.;=]*?\b(?:hold|true|coincidence|chance|theorem)\w*\b", re.IGNORECASE
)
_OTHER_CLAIMS = frozenset(
    {"identity", "step", "equation", "formula", "inequality", "function", "series", "sequence", "mean", "median"}
    | {"curve", "axis", "slope", "slopes", "graph", "value", "values", "number", "numbers"}
    | {"sin", "cos", "tan", "derivative", "integral", "matrix", "probability", "sum", "test", "limit", "expression"}
)


def boost_relation_inspection(query: SearchQuery, scores: Scores) -> None:
    """inspect_relation."""
    if query.words & {"inspect", "relation", "relationship"}:
        scores["inspect_relation"] += 6.0
    if not _A_CHECK_RE.search(query.raw):
        return
    is_general = bool(re.search(rf"\b{_WHATEVER_THE_FIGURE}", query.lower))
    if _A_RELATION_RE.search(query.raw) or (is_general and _ON_OR_UPRIGHT_RE.search(query.raw)):
        scores["inspect_relation"] += 18.0 if is_general else 8.0
    elif is_general and _IT_HOLDS_RE.search(query.raw) and not query.words & _OTHER_CLAIMS and "=" not in query.raw:
        scores["inspect_relation"] += 12.0


def boost_polygons(query: SearchQuery, scores: Scores) -> None:
    """The polygon tools, for each polygon's name."""
    if query.words & {"triangle", "quadrilateral", "pentagon", "hexagon", "rectangle", "square"}:
        scores["create_polygon"] += 4.0
        scores["update_polygon"] += 4.0
