"""Graphs of vertices and edges."""

from __future__ import annotations

import re

from server.tool_search.intents.vocabulary import NUMBER_LIST_RE
from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores

# "graph" means a graph of vertices and edges (generate_graph) rather than the plot of
# a function when the query names that structure (GRAPH_STRUCTURE_WORDS). Two weaker
# signals count only when nothing ties "graph" to another tool (_OTHER_GRAPH_WORDS or
# function notation): vertices and edges named in geometric terms ("points ...
# segments", "connect"), and a bare request such as "create a graph" or "build graph G1".
# Graph-analysis words only cancel the function-plot penalty; analyze_graph has its own boosts.
GRAPH_STRUCTURE_WORDS = frozenset(
    {"vertex", "vertices", "edge", "edges", "node", "nodes", "directed", "undirected", "weighted", "network"}
)
GRAPH_ANALYSIS_WORDS = frozenset(
    {"shortest", "path", "bfs", "dfs", "mst", "topological", "spanning", "adjacency", "degree", "dag", "tree"}
)
# Words that mark a correlation question as graph theory. The unambiguous ones count alone;
# the everyday ones ("tree height", "path length", "triangle vertices", "a graph" meaning a
# plot) only in pairs, and none of them when the query gives number lists to correlate.
GRAPH_THEORY_ONLY_WORDS = frozenset(
    {"bfs", "dfs", "mst", "topological", "spanning", "adjacency", "dag", "dags", "undirected"}
)
_GRAPH_THEORY_AMBIGUOUS_WORDS = frozenset(
    {"graph", "graphs", "edge", "edges", "node", "nodes", "network", "networks", "tree", "trees"}
    | {"vertex", "vertices", "path", "paths", "shortest", "weighted", "degree", "directed"}
)
_GRAPH_VERTEX_WORDS = frozenset({"point", "points"})
_GRAPH_EDGE_WORDS = frozenset({"segment", "segments", "connect", "connected", "connecting", "connects"})
# Words that make "graph" another tool's object: plots and charts, curves and functions,
# shapes, calculus, statistics and the coordinate system.
_OTHER_GRAPH_WORDS = frozenset(
    {"bar", "bars", "chart", "histogram", "distribution", "normal", "gaussian", "bell", "probability"}
    | {"binomial", "poisson"}
    | {"scatter", "scatterplot", "box", "boxplot", "whisker", "whiskers", "bins"}
    | {"data", "regression", "line", "lines", "linear", "trend"}
    | {"parametric", "polar", "cartesian", "coordinate", "coordinates", "axes", "axis", "grid"}
    | {"piecewise", "inequality", "inequalities", "function", "functions", "curve", "curves", "equation"}
    | {"sequence", "sequences", "cobweb", "orbit", "recursive", "recursion", "recurrence", "fibonacci"}
    | {"equations", "plot", "plotted", "parabola", "polynomial", "quadratic", "squared", "cubed"}
    | {"sin", "cos", "tan", "exp", "ln", "log", "sqrt", "abs", "absolute", "value"}
    | {"circle", "circles", "ellipse", "ellipses", "triangle", "polygon", "arc", "angle"}
    | {"derivative", "integral", "tangent", "slope", "area"}
)
# Function notation such as "f(x)", "y = ...", "x^2", "x > 3", "1/x".
_FUNCTION_NOTATION_RE = re.compile(r"\b[a-z]\(\s*[a-z]\s*\)|[=^<>/+*]")
# "create a graph", "build graph G1", "make a new graph called net": nothing but the request.
_BARE_GRAPH_REQUEST_RE = re.compile(
    r"^\s*(?:please\s+)?(?:create|build|make|generate|construct)\s+(?:(?:a|an|the|new)\s+)*graph"
    r"(?:\s+(?:named|called))?(?:\s+[a-z]\w*)?\s*[.!]?\s*$"
)
# Graph structure written out between point-like names (one capital letter, optional digits
# and primes) in the query as typed: an edge "A->B" between two different vertices (not
# "x -> 2x" or "f: R -> R"), or a list of two or more "A-B" pairs.
# Named graph families ("bipartite graph", "complete graph", "star graph") count too.
_VERTEX_NAME = r"[A-Z]\d*'*"
_EDGE_LIST_RE = re.compile(
    rf"\b({_VERTEX_NAME})\s*->\s*(?!\1(?![\w']))(?:{_VERTEX_NAME})(?![\w'])"
    rf"|\b{_VERTEX_NAME}\s*-\s*{_VERTEX_NAME}\s*,\s*{_VERTEX_NAME}\s*-\s*{_VERTEX_NAME}(?![\w'])"
)
_GRAPH_FAMILY_RE = re.compile(r"\b(?:bipartite|complete|star|cycle|wheel|petersen|tree)\s+graphs?\b")
# "connect A and B", "join the midpoints": a segment. The verb needs points to join, and
# never boosts when the query is about graphs, functions or forming a shape.
_CONNECT_WORDS = frozenset({"connect", "connects", "connecting", "join", "joins", "joining"})
_CONNECT_OBJECT_WORDS = frozenset(
    {"point", "points", "midpoint", "midpoints", "endpoint", "endpoints", "segment", "segments", "line", "lines"}
)
_CONNECT_EXCLUDED_WORDS = frozenset(
    {"graph", "graphs", "network", "node", "nodes", "edge", "edges", "vertex", "vertices"}
    | {"function", "functions", "curve", "curves", "form", "forming", "forms", "make", "making"}
    | {"triangle", "polygon", "quadrilateral", "square", "rectangle", "pentagon", "hexagon", "shape"}
    # another drawable named as the link: "connect P and Q with a vector", "join A and B with an arc"
    | {"vector", "vectors", "arc", "arcs", "circle", "circles", "ellipse", "ray", "rays", "angle", "polygons"}
)
# Point names such as A, B or A' in the query as typed; "connect A and B" needs two of
# them (the pronoun "I" is not one).
_POINT_NAME_RE = re.compile(r"\b[A-Z]'*(?![\w'])")


def describes_graph_structure(query: SearchQuery) -> bool:
    """Whether a query means a graph of vertices and edges."""
    return ("graph" in query.words and _means_graph_structure(query)) or bool(
        query.words & {"node", "nodes"} and query.words & {"edge", "edges"}
    )


def _means_graph_structure(query: SearchQuery) -> bool:
    """Whether a query that says "graph" means vertices and edges, not a function plot."""
    if query.words & GRAPH_STRUCTURE_WORDS or _GRAPH_FAMILY_RE.search(query.lower):
        return True
    if query.words & _OTHER_GRAPH_WORDS:
        return False
    if _EDGE_LIST_RE.search(query.raw):  # before the notation check: "->" contains ">"
        return True
    if _FUNCTION_NOTATION_RE.search(query.lower):
        return False
    if query.words & _GRAPH_VERTEX_WORDS and query.words & _GRAPH_EDGE_WORDS:
        return True
    return _BARE_GRAPH_REQUEST_RE.match(query.lower) is not None


def names_graph_theory(query: SearchQuery) -> bool:
    """Whether a query uses graph-theory words (one unambiguous word, or two everyday ones)
    and gives no number lists, which make it a data question."""
    if NUMBER_LIST_RE.search(query.raw):
        return False
    return bool(query.words & GRAPH_THEORY_ONLY_WORDS) or len(query.words & _GRAPH_THEORY_AMBIGUOUS_WORDS) >= 2


def boost_graph_theory(query: SearchQuery, scores: Scores) -> None:
    """The graph tools, only next to words of graph theory."""
    if describes_graph_structure(query):
        scores["generate_graph"] += 8.0
        scores["analyze_graph"] += 4.0
    elif _asks_to_connect_points(query):
        scores["create_segment"] += 6.0
    if query.words & {"shortest", "bfs", "dfs", "mst", "topological", "spanning", "degree"}:
        scores["analyze_graph"] += 8.0
    if "graph" in query.words and query.words & {"analysis", "analyze", "statistics", "degree"}:
        scores["analyze_graph"] += 6.0


def _asks_to_connect_points(query: SearchQuery) -> bool:
    """Whether a query asks for a segment: "connect A and B", "connect the points with segments"."""
    return (
        bool(query.words & _CONNECT_WORDS)
        and not query.words & _CONNECT_EXCLUDED_WORDS
        and (bool(query.words & _CONNECT_OBJECT_WORDS) or len(set(_POINT_NAME_RE.findall(query.raw)) - {"I"}) >= 2)
    )
