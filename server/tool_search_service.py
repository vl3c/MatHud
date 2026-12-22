"""
MatHud Tool Search Service

Provides tool discovery via fast local keyword/category matching (default)
or AI-powered semantic matching.  The search mode is selected by the
``TOOL_SEARCH_MODE`` environment variable:

* ``local``  -- keyword + category index, no API call
* ``api``   -- original GPT-based semantic search
* ``hybrid`` (default) -- local first, fall back to API when confidence is low

Dependencies:
    - server.ai_model: AI model configuration
    - server.functions_definitions: Tool definitions to search through
    - openai: OpenAI API client (only needed for ``api`` / ``hybrid`` modes)
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple, TypedDict

from openai import OpenAI

from server.ai_model import PROVIDER_LOCAL_AGENT, PROVIDER_OPENAI, AIModel
from server.env_config import get_api_key
from server.functions_definitions import FUNCTIONS, FunctionDefinition

_logger = logging.getLogger("mathud")

# Tools to exclude from search results (meta-tools that shouldn't be recommended)
EXCLUDED_FROM_SEARCH = frozenset({"search_tools"})

# Model for API tool search when no model is given, and in place of models that
# cannot run it: the search request sends reasoning_effort "none", which
# GPT-6 Astra rejects.
API_SEARCH_FALLBACK_MODEL = "gpt-6-luna"
_MODELS_REJECTING_NO_REASONING = frozenset({"gpt-6-astra"})

# Destructive tools (delete_*/clear_*/reset_*) rank below every other match unless
# the query contains one of these words.
DESTRUCTIVE_TOOL_PREFIXES = ("delete_", "clear_", "reset_")
DESTRUCTIVE_QUERY_WORDS = frozenset(
    {"delete", "remove", "erase", "clear", "reset", "wipe", "rid", "destroy", "clean", "fresh"}
)

# Inflected destructive verbs ("deletes", "deleting", "erased", "clearing", ...) are
# folded to their base form before scoring so they count like the plain verb.
_DESTRUCTIVE_INFLECTION_RE = re.compile(
    r"^(?:(delet|remov|eras|wip)(?:es|ed|ing)"
    r"|(clear|reset|destroy)(?:s|ed|ing|ting)"
    r"|(drop)(?:s|ped|ping)?)$"
)
# "drop" means delete, except in "drop a perpendicular/altitude".
_DROP_CONSTRUCTION_WORDS = frozenset({"perpendicular", "altitude", "height", "normal", "foot"})

# run_tests is only offered when the query mentions tests.
TEST_QUERY_WORDS = frozenset({"test", "tests", "testing"})

# A function applied to a single number, e.g. "f(3)" or "g(-2.5)".
_FUNCTION_AT_POINT_RE = re.compile(r"\b[a-z]\w*\(\s*-?\d+(?:\.\d+)?\s*\)")
# A one-letter function, a defined one rather than sqrt(12), applied to a constant:
# numbers, operators, parentheses, pi, e and sqrt, e.g. "f(3)", "f(1/3)", "f(pi/4)",
# "f(sqrt(2))", but not "f(x)". Only read in exact queries: elsewhere "a(1/2)x" or
# "part b(1/2)" is rarely a function value. The bounded repeats keep a long query linear.
_NAMED_FUNCTION_AT_POINT_RE = re.compile(
    r"\b[a-z]\((?=[^)]{0,40}(?:\d|\bpi\b|\be\b))(?:[\d.+\-*/^\s()]|\bpi\b|\be\b|\bsqrt\b){1,40}\)"
)
# Measurements a tool takes (calculate_area): an "exact" one still goes to that tool first.
# No tool measures a distance or a segment's length, and create_angle draws an angle in
# decimal degrees, so an exact distance, length or angle goes to simplify. A curve's length
# (_CURVE_LENGTH_RE) has arc_length.
_MEASUREMENT_WORDS = frozenset({"area"})

# The length of a curve, which arc_length measures: "arc length", "the length of the curve",
# "the curve's length", "how long is the graph of e^x", "the perimeter of the cardioid",
# "the circumference of an ellipse", "the length of the arc AB" (a circle arc). Not a segment,
# side, vector or polygon.
_CURVE_NOUNS = (
    r"(?:curves?|graphs?|spirals?|parabolas?|cardioids?|lima[cç]ons?|lemniscates?|roses?|astroids?"
    r"|cycloids?|catenary|catenaries|ellipses?|helix|loops?|arcs?"
    r"|(?:sine|cosine) (?:curve|wave)s?|trajector(?:y|ies)|paths? of (?:the |a )?(?:particle|point|curve))"
)
_CURVE_LENGTH_RE = re.compile(
    r"\barc[\s-]*lengths?\b"
    # (not a parabola's or ellipse's focal length, latus rectum length or axis length)
    rf"|(?<!focal\s)(?<!rectum\s)(?<!axis\s)\b(?:length|perimeter|circumference)s?\s+of\s+(?:(?:the|a|an|this|that|its|one)\s+)?(?:[\w()-]+\s+)?{_CURVE_NOUNS}"
    rf"|\b{_CURVE_NOUNS}(?:'s)?\s+(?:arc\s+)?(?:length|perimeter|circumference)\b"
    rf"|\bhow\s+long\s+is\s+(?:the\s+|a\s+|this\s+)?(?:[\w()-]+\s+)?{_CURVE_NOUNS}"
    # "the length of y = x^2 from 0 to 1", "length of sin(x) on [0, pi]", "length of r = 2θ"
    r"|\b(?:length|perimeter|circumference)\s+of\s+(?:the\s+)?(?:function\s+)?"
    r"(?:[yr]\s*=|[a-z]\s*\(\s*[a-z]\s*\)\s*=|x\s*\(\s*t\s*\)|x\s*\^|(?:sin|cos|tan|ln|log|exp|sqrt|cosh|sinh)\s*\(|e\s*\^)"
)
# One arch, petal or loop of a curve: "the length of one arch of the cycloid", "one petal of r = sin(2θ)"
_CURVE_PART_LENGTH_RE = re.compile(
    r"\b(?:length|perimeter)\s+of\s+(?:one|each|an?|the|a\s+single)\s+(?:arch|petal|loop|leaf|leaves|turn)(?:es|s)?\b"
)
# "Plot the cardioid r = 1 + cos(θ) and compute its perimeter": a curve's length by pronoun,
# when the query names a curve
_ITS_LENGTH_RE = re.compile(r"\b(?:its|their)\s+(?:arc\s+)?(?:length|perimeter|circumference)s?\b")
# ... unless "its" may be a polygon or segment's, or the length is optimised ("a rectangle inscribed
# under y = 4 - x^2; maximize its perimeter")
_ITS_OTHER_SHAPE_RE = re.compile(
    r"\b(?:rectangles?|triangles?|squares?|polygons?|segments?|lines?|sides?|chords?|ladders?|fences?)\b"
    r"|\b(?:maximi[sz]e|minimi[sz]e|maximum|minimum|largest|smallest|greatest|least|optimi[sz]e)\b"
)
_NAMES_CURVE_RE = re.compile(
    rf"\b{_CURVE_NOUNS}|\by\s*=|\br\s*=[^,;.]*(?:θ|theta)|\b[a-z]\s*\(\s*[a-z]\s*\)\s*=|\bx\s*\(\s*t\s*\)|\b(?:parametric|polar)\b"
)
# A graph of vertices and edges named or placed: "graph G", "in G1", "in the graph", "A-B-C-A"
_NAMED_GRAPH_RE = re.compile(
    r"\b[Gg]raph\s+[A-Z]\w*\b|\b[Ii]n\s+(?:the\s+|this\s+)?graph\b|\bin\s+G\d*\b|\b[A-Z]\s*-\s*[A-Z]\s*-\s*[A-Z]\b"
)
# Words for a length that, without a curve, is not arc_length's ("the length of segment AB")
_LENGTH_WORDS = frozenset({"length", "lengths", "long", "perimeter", "circumference"})
# "The distance travelled along (x(t), y(t))": arc length when the motion is in the plane
_DISTANCE_TRAVELLED_RE = re.compile(
    r"\bdistances?\s+(?:travel+ed|covered|walked|moved)\b|\btotal\s+distance\b|\bhow\s+far\s+does\b.*\btravel"
)
# Motion along a line, from a velocity or a position: the distance travelled is an integral
# of |v(t)| ("v(t) = 10 - 2t, find the total distance from t = 0 to 8")
_LINE_MOTION_WORDS = frozenset({"velocity", "speed", "position", "particle", "displacement"})
_LINE_MOTION_RE = re.compile(r"\b[vsx]\s*\(\s*t\s*\)")
# A distance travelled that is not the length of a path given by positions: from velocity
# components ("dx/dt = 3t^2 and dy/dt = 2t", "velocity vector (2t, 3t^2)") the distance is the
# integral of the speed; a scalar velocity "v(t) = 2t - 4" is motion along a line; a projectile's
# horizontal or vertical distance is a coordinate, not a length
_NOT_PATH_DISTANCE_RE = re.compile(
    r"\bd[xy]\s*/\s*dt\b|\b[xy]\s*'\s*\(\s*t\s*\)|\bvelocity\s+vectors?\b"
    r"|\bvelocity\s+(?:is\s+|of\s+)?(?:v\s*\(\s*t\s*\)\s*=\s*)?[(<]"
    r"|\bv\s*\(\s*t\s*\)\s*=\s*[^\s]"
    r"|\bhorizontal(?:ly)?\b|\bvertical(?:ly)?\b|\bheight\b|\bshortest\b"
)
# A path between named points ("from A to B to C") is a polyline or a graph path
_BETWEEN_POINTS_RE = re.compile(r"\bfrom\s+[A-Z]\s+to\s+[A-Z]\b")
# Velocity components: integrate the speed sqrt(x'(t)^2 + y'(t)^2)
_VELOCITY_COMPONENTS_RE = re.compile(
    r"\bd[xy]\s*/\s*dt\b|\b[xy]\s*'\s*\(\s*t\s*\)|\bvelocity\s+vectors?\b"
    r"|\bvelocity\s+(?:is\s+|of\s+)?(?:v\s*\(\s*t\s*\)\s*=\s*)?[(<]|\bv\s*\(\s*t\s*\)\s*=\s*[(<]"
)
# Motion in the plane: a pair (x(t), y(t)) that is not a call such as v(t), both x(t) and y(t)
# (or x = ... t and y = ... t), along y = f(x) or r = f(θ), or a word for a curve
_PLANE_MOTION_RE = re.compile(
    r"(?<![\w)])\(\s*[^,;=]*(?<![a-z])t\b[^,;=]*,[^,;=]*(?<![a-z])t\b"
    r"|\bx\s*\(\s*t\s*\)[^.;]*\by\s*\(\s*t\s*\)"
    r"|\bx\s*=[^,;]*(?<![a-z])t\b[,;]?[^.;]*\by\s*=[^,;]*(?<![a-z])t\b"
    r"|\balong\s+(?:the\s+(?:graph\s+of\s+)?)?[yr]\s*="
    r"|\bparametric|\bplane\b|\bcurve\b|\bpath\b"
)

# "graph" means a graph of vertices and edges (generate_graph) rather than the plot of
# a function when the query names that structure (_GRAPH_STRUCTURE_WORDS). Two weaker
# signals count only when nothing ties "graph" to another tool (_OTHER_GRAPH_WORDS or
# function notation): vertices and edges named in geometric terms ("points ...
# segments", "connect"), and a bare request such as "create a graph" or "build graph G1".
# Graph-analysis words only cancel the function-plot penalty; analyze_graph has its own boosts.
_GRAPH_STRUCTURE_WORDS = frozenset(
    {"vertex", "vertices", "edge", "edges", "node", "nodes", "directed", "undirected", "weighted", "network"}
)
_GRAPH_ANALYSIS_WORDS = frozenset(
    {"shortest", "path", "bfs", "dfs", "mst", "topological", "spanning", "adjacency", "degree", "dag", "tree"}
)
# Words that mark a correlation question as graph theory. The unambiguous ones count alone;
# the everyday ones ("tree height", "path length", "triangle vertices", "a graph" meaning a
# plot) only in pairs, and none of them when the query gives number lists to correlate.
_GRAPH_THEORY_ONLY_WORDS = frozenset(
    {"bfs", "dfs", "mst", "topological", "spanning", "adjacency", "dag", "dags", "undirected"}
)
_GRAPH_THEORY_AMBIGUOUS_WORDS = frozenset(
    {"graph", "graphs", "edge", "edges", "node", "nodes", "network", "networks", "tree", "trees"}
    | {"vertex", "vertices", "path", "paths", "shortest", "weighted", "degree", "directed"}
)
_NUMBER_LIST_RE = re.compile(r"\[\s*[-+.]?\d")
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
# Sequence and iteration words (_boost_sequence_tools): terms of a sequence go to plot_sequence,
# an iteration's orbit to plot_cobweb.
_SEQUENCE_WORDS = frozenset(
    {"sequence", "sequences", "recursive", "recursion", "recurrence", "recursively", "fibonacci", "recursions"}
)
_COBWEB_WORDS = frozenset({"cobweb", "cobwebs", "orbit", "orbits", "staircase"})
# "the orbit of a satellite", "an elliptical orbit": a curve, not an iteration's orbit
_PHYSICAL_ORBIT_WORDS = frozenset(
    {"satellite", "satellites", "planet", "planets", "moon", "elliptical", "circular", "parametric", "radius"}
)
_ITERATION_WORDS = frozenset({"iterate", "iterates", "iteration", "iterations", "iterating", "iterated"})
# "5 iterations of Newton's method": a root finder's iterations, not an orbit to draw
_ROOT_METHOD_WORDS = frozenset({"newton", "newtons", "raphson", "bisection", "secant"})
# "find the root of x^3 - 2x - 5 by iteration" names f, not an iteration g and a start: solve_numeric
_ROOT_WORDS = frozenset({"root", "roots", "zero", "zeros", "solution", "solutions"})
# g(x) = ..., x = cos(x), x -> cos(x): the map to iterate is given
_ZERO_START_RE = re.compile(r"\b(?:from|at)\s+zero\b")
# "iterate cos(x) from 1 and find the solution" (the verb names the map first; "by iteration" does not),
# and x = 1 + 1/x (an x on both sides)
_ITERATION_MAP_RE = re.compile(
    r"\bg\s*\(\s*x\s*\)|\bx\s*=\s*[a-z]+\s*\(|\bx\s*->"
    r"|(?<![a-z])x\s*=[^=,;?]*?(?<![a-z])x(?![a-z])"
    r"|\b(?:iterat(?:e|es|ing)|iteration\s+(?:of|on))\s+(?:the\s+(?:map|function)\s+)?"
    r"(?!over\b|through\b|to\b|until\b|it\b|this\b|the\b|a\b|an\b)"
)
# x(t+1) = ...: a discrete-time iteration in t, not a parametric curve
_DISCRETE_TIME_RE = re.compile(r"\(\s*t\s*[-+]\s*1\s*\)")
# "for 20 steps": iterations of a recursion, not the steps of a derivation
_COUNTED_STEPS_RE = re.compile(r"\b\d+\s+steps\b")
# A sum or series of terms is a computation, not a plot of the terms (nor an orbit)
_SEQUENCE_SUM_WORDS = frozenset({"sum", "sums", "summation", "series", "sigma"})
# A limit or convergence test of a sequence is a computation; an iteration's convergence is a cobweb
_SEQUENCE_LIMIT_WORDS = frozenset(
    {"limit", "limits", "converge", "convergent", "converges", "diverge", "divergent", "diverges"}
    | {"test", "nth", "formula"}
)
_STABILITY_WORDS = frozenset({"stable", "unstable", "stability", "attracting", "repelling", "attract", "repel"})
# Geometric objects and transformations ("a sequence of circles", "rotate orbit by 45 degrees",
# where orbit names an ellipse)
_SEQUENCE_OBJECT_WORDS = frozenset(
    {"point", "points", "circle", "circles", "segment", "segments", "triangle", "triangles", "ellipse"}
    | {"polygon", "polygons", "square", "squares", "rectangle", "rectangles", "vector", "vectors", "angle"}
    | {"angles", "label", "labels", "arc", "arcs", "line", "lines", "ellipses", "named"}
    | {"rotate", "reflect", "translate", "rotations", "transformations", "transformation", "degrees"}
)
# Sequences of actions, steps, transformations or graph traversals are not number sequences
_NOT_NUMBER_SEQUENCE_WORDS = _SEQUENCE_OBJECT_WORDS | frozenset(
    {"undo", "redo", "actions", "action", "steps"}
    | {"traversal", "topological", "vertices", "vertex", "nodes", "edges", "bfs", "dfs", "path", "dag"}
)
_SEQUENCE_REQUEST_EXCLUDED_WORDS = frozenset(
    {"delete", "remove", "erase", "clear", "zoom", "save", "load", "workspace", "workspaces"}
)
# "the first 10 terms of 2^n": terms to list and plot
_FIRST_TERMS_RE = re.compile(r"\bfirst\s+\d+\s+terms\b")
# "the 10th term of the arithmetic sequence": a value to compute
_ORDINAL_TERM_RE = re.compile(r"\b\d+(?:st|nd|rd|th)\s+term")
# "iterate over the vertices": a graph traversal, not an iteration of a function
_NOT_ITERATION_WORDS = (_SEQUENCE_OBJECT_WORDS - {"point", "points"}) | frozenset(
    {"vertices", "vertex", "nodes", "edges", "graph", "tree", "dag", "bfs", "dfs", "traversal", "list", "workspaces"}
)
_NOT_ITERATION_WORDS = _NOT_ITERATION_WORDS | _PHYSICAL_ORBIT_WORDS
# u(n), a(n), u(n-1), x(n+1), a_n, u_{n-1}: a term of a sequence
_SEQUENCE_TERM_RE = re.compile(r"(?<![a-z])[a-mo-z]\s*\(\s*n\s*(?:[-+]\s*\d\s*)?\)|\b[a-z]_\{?n\b")
# u(n-1), a(n-2): a previous term of a recursion
_PREVIOUS_TERM_RE = re.compile(r"(?<![a-z])[a-mo-z]\s*\(\s*n\s*-\s*[12]\s*\)")
# x(n+1) = ..., x_{n+1}: a first-order iteration, drawn as a cobweb
_NEXT_TERM_RE = re.compile(r"(?<![a-z])[a-mo-z]\s*\(\s*n\s*\+\s*1\s*\)|\b[a-z]_[({]?n\s*\+\s*1")
_PLOT_NOUN_WORDS = frozenset({"diagram", "diagrams", "plot", "plots", "chart", "picture"})
# "plot the convergent sequence 1/n": a plot request, whatever else it asks about the sequence
_SEQUENCE_PLOT_VERBS = frozenset({"plot", "plots", "plotting", "graph", "draw", "sketch", "visualize", "visualise"})
# Data-plot words: histograms, box plots and scatter plots; fit words send a scatter request
# to fit_regression.
_HISTOGRAM_WORDS = frozenset({"histogram", "histograms", "bin", "bins", "binned", "binning"})
_BOX_PLOT_WORDS = frozenset({"boxplot", "boxplots", "whisker", "whiskers"})
_SCATTER_WORDS = frozenset({"scatter", "scatterplot", "scatterplots"})
_FIT_WORDS = frozenset({"fit", "fitting", "fitted", "regression", "trend", "best"})
# A custom fit asked for without "fit" or "regression": "a*x^2 + b best fits the data", "fits the
# points", "use least squares to find a and b in y = a*e^(b*x)" (but not the least-squares
# solution of a linear system Ax = b, which is linear algebra).
_FIT_PHRASE_RE = re.compile(
    r"\bbest[- ]fits?\b|\bfits?\s+best\b|\bleast[- ]squares?\b"
    r"|\bfits?\s+(?:the\s+|these\s+|my\s+|our\s+|this\s+)?(?:data|points|measurements|observations|readings)\b"
)
_LEAST_SQUARES_ALGEBRA_RE = re.compile(
    r"\b[a-z]\s*\*?\s*x\s*=\s*b\b|\bsystem\b|\boverdetermined\b|\bnormal equations\b|\bmatri(?:x|ces)\b|\[\["
)
# "the data follows y = a*exp(b*x); find a and b", "model the data with y = a*sin(b*x)"
_DATA_WORDS = frozenset({"data", "measurements", "observations", "dataset", "readings"})
_DATA_MODEL_WORDS = frozenset({"model", "follows", "constants", "find", "estimate", "determine"})
# Words that ask for descriptive statistics ("the standard deviation of the data and a histogram").
_DESCRIPTIVE_STATISTICS_WORDS = frozenset(
    {"descriptive", "stats", "statistics", "mean", "median", "average", "stdev", "std", "sd", "deviation"}
    | {"quartile", "quartiles", "iqr", "interquartile"}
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
# Function names and notation that make "graph" a function plot (draw_function).
# "y = ..." or "f(x) = ..." is a function even when the query also mentions points
# ("graph y = sin(x) and mark the points where it crosses zero").
_FUNCTION_DEFINITION_RE = re.compile(r"(?:^|[^\w(])(?:y|[a-z]\(\s*[a-z]\s*\))\s*=")
# Distribution words for compute_distribution and plot_distribution (_boost_distribution_tools).
_DISTRIBUTION_NAME_WORDS = frozenset(
    {"binomial", "poisson", "chi", "chisquared", "student", "students", "gaussian"}
    | {"normalcdf", "normalpdf", "invnorm", "binompdf", "binomcdf", "poissonpdf", "poissoncdf"}
    | {"tcdf", "tpdf", "invt", "chicdf", "chi2cdf", "fcdf", "geometpdf", "geometcdf", "invbinom"}
)
_AMBIGUOUS_DISTRIBUTION_WORDS = frozenset({"normal", "exponential", "uniform", "geometric"})
_DISTRIBUTION_CONTEXT_WORDS = frozenset(
    {"distribution", "distributions", "distributed", "random", "variable", "probability", "probabilities"}
    | {"pdf", "cdf", "pmf", "density", "quantile", "quantiles", "freedom", "trials", "success", "successes"}
)
_PROBABILITY_WORDS = frozenset(
    {"probability", "probabilities", "pdf", "cdf", "pmf", "quantile", "quantiles", "critical", "invnorm"}
    | {"normalcdf", "normalpdf", "binompdf", "binomcdf", "poissonpdf", "poissoncdf", "tcdf", "tpdf", "invt"}
    | {"chicdf", "chi2cdf", "fcdf", "geometpdf", "geometcdf", "invbinom", "likely", "chance", "odds"}
)
_PICTURE_WORDS = frozenset(
    {"plot", "draw", "graph", "sketch", "shade", "shaded", "shading", "show", "display", "visualize"}
    | {"visualise", "picture", "curve", "bars", "histogram", "create", "make", "put", "canvas"}
)
# -- Implicit curves and inequality regions (draw_implicit_curve, shade_inequality) --
# Math in a query is read around each relation sign: the operand runs to the nearest comma,
# semicolon, other sign or English word that cannot be part of an expression.
_RELATION_SIGN_RE = re.compile(r"<=|>=|=<|=>|≤|≥|<(?!-)|(?<!-)>|(?<![<>=!])=(?![=<>])")  # not arrows -> <-
# "a" is a parameter next to an operator ("y > a*x", "y < 2x + a") or opening the operand after
# a sign ("x = a"), otherwise an article ("a circle", "x = 3 through a", "A line x = 3, plot it")
_OPERAND_STOP_PATTERN = (
    r"[,;:?!]|<=|>=|=<|=>|≤|≥|<|>|=|\b(?:and|or|for|when|if|where|with|from|to|then|than|is|are|of|on|in|the|an"
    r"|(?<![-*^+/(=<>≤≥])(?<![-*^+/(=<>≤≥]\s){opening}a(?!\s*[-*^+/()=<>≤≥])"
    r"|plot|graph|draw|shade|sketch|show|region|inequality|inequalities|equation|curve|call|name|named|it|as"
    r"|over|between|above|below|under|inside|outside|color|colour|red|blue|green)\b|\.(?:\s|$)"
)
_OPERAND_STOP_RE = re.compile(_OPERAND_STOP_PATTERN.format(opening=""))  # the text before a sign
_RIGHT_OPERAND_STOP_RE = re.compile(_OPERAND_STOP_PATTERN.format(opening=r"(?<!\A)(?<!\A\s)"))
# y0, x1 are names of their own ("y = y0 + A*sin(x)"); x2, y3 are pasted powers ("x2 + y2 = 25")
_Y_VARIABLE_RE = re.compile(r"(?<![a-z_])(?:y|xy|yx)(?![a-z_(01])|(?<![a-z_])x\*?y(?![a-z_(01])")
_X_VARIABLE_RE = re.compile(r"(?<![a-z_])x(?![a-z_(01])|(?<![a-z_])xy(?![a-z_(01])")
# y in a form no function y = f(x) has: a power, a product with x, inside a function, |y|
_NONLINEAR_Y_RE = re.compile(
    r"(?<![a-z_])y\s*(?:\^|\*\*|²|³)|(?<![a-z_])x\s*\*?\s*y(?![a-z_(])|(?<![a-z_])xy(?![a-z_(])"
    r"|\b(?:sin|cos|tan|exp|ln|log|sqrt|abs|cbrt)\s*\([^)]*(?<![a-z_])y(?![a-z_])|e\s*\^\s*\(?\s*y(?![a-z_])"
    r"|\|\s*y\s*\||\([^()]*(?<![a-z_])y(?![a-z_])[^()]*\)\s*(?:\^|\*\*|²)"
)
# Words that ask for something other than a picture of the relation: solving, systems,
# intersections, derivatives (implicit differentiation), distributions
_IMPLICIT_EXCLUDED_WORDS = frozenset(
    {"solve", "solving", "intersection", "intersections", "intersect", "meet", "meets", "derivative"}
    | {"differentiate", "differentiation", "dy", "dx", "slope", "tangent", "normal", "probability", "distribution"}
    | {"parametric", "polar", "piecewise", "evaluate", "simplify", "factor", "expand", "check", "steps"}
    | {"intersects", "crosses", "confirm", "verify", "prove", "reflect", "mirror", "across", "rotate"}
    | {"translate", "rules", "rule", "when", "otherwise", "complete", "rewrite"}
    # Measuring or other objects: "the area of the region x^2 + y^2 <= 4", "arc length of
    # x^2 + y^2 = 1", "the intercepts of 2x + 3y = 6", "zoom so that -10 < x < 10", "a segment
    # from x = 0 to x = 5", "shade between it and y = 0" (a colored area)
    | {"zoom", "segment", "segments", "histogram", "histograms", "between", "under", "vector", "vectors"}
)
# Measuring words: with a graph verb ("plot x^2 + y^2 = 4 and find its perimeter") the
# relation is still drawn, ranked under the measuring tool; without one it is not drawn
_IMPLICIT_MEASURE_WORDS = frozenset(
    {"integrate", "integral", "arc", "perimeter", "circumference", "intercept", "intercepts", "calculate"}
    | {"compute", "measure", "how", "distance", "find"}
)
# "the area of the region ...", "the length of the curve ...": a measurement
_IMPLICIT_MEASURE_RE = re.compile(r"\b(?:area|length|size)\s+(?:of|is|enclosed|inside|bounded)\b")
# A relation in x and y is drawn or shaded only when the query asks for a picture: bare
# relations ("2x + 3y = 7 and x - y = 4") are equations to solve
_IMPLICIT_PICTURE_WORDS = frozenset(
    {"draw", "plot", "graph", "sketch", "show", "display", "visualize", "visualise", "trace", "shade"}
    | {"shaded", "shading", "region", "regions", "feasible", "curve", "curves", "implicit", "implicitly"}
    | {"conic", "locus", "contour", "picture", "highlight", "color", "colour", "fill", "look", "looks"}
)
# Function names that may lead or end an operand; other words are English around the math
_OPERAND_FUNCTION_WORDS = frozenset({"sin", "cos", "tan", "exp", "ln", "log", "sqrt", "abs", "cbrt", "pi", "e"})
_GRAPH_VERBS = frozenset({"draw", "plot", "graph", "sketch", "show", "display"})
# Verbs that ask for the relation's picture even next to a measurement ("shade ... and find the
# corner points")
_DRAWING_VERBS = _GRAPH_VERBS | {"shade", "fill", "color", "colour"}
# Words that make a relation sign in x alone a region to shade ("graph the inequality x > 2")
_REGION_WORDS = frozenset({"shade", "shaded", "shading", "region", "inequality", "inequalities", "feasible", "half"})


def _relation_operands(raw_lower: str) -> List[Tuple[str, str, str]]:
    """(left operand, sign, right operand) around each relation sign of a query."""
    found: List[Tuple[str, str, str]] = []
    for match in _RELATION_SIGN_RE.finditer(raw_lower):
        before = raw_lower[: match.start()]
        after = raw_lower[match.end() :]
        stops = list(_OPERAND_STOP_RE.finditer(before))
        left = before[stops[-1].end() :] if stops else before
        stop = _RIGHT_OPERAND_STOP_RE.search(after)
        right = after[: stop.start()] if stop else after
        found.append((_trim_words(left, leading=True), match.group(0), _trim_words(right, leading=False)))
    return found


def _trim_words(operand: str, leading: bool) -> str:
    """The operand without English words before it (leading) or after it: "parabola y" -> "y"."""
    parts = operand.split()
    while parts:
        part = parts[0] if leading else parts[-1]
        # Two-letter words go too ("given by y", "show me y"), but not the products xy and yx
        if not (part.isalpha() and len(part) > 1 and part not in _OPERAND_FUNCTION_WORDS | {"xy", "yx"}):
            break
        parts.pop(0 if leading else -1)
    return " ".join(parts)


def _explicit_function(raw_lower: str) -> bool:
    """Whether the query writes y = f(x) or f(x) = ... with x on the right and no y."""
    return any(
        sign == "="
        and re.fullmatch(r"y|[a-z]\(\s*x\s*\)", left)
        and _X_VARIABLE_RE.search(right)
        and not _Y_VARIABLE_RE.search(right)
        for left, sign, right in _relation_operands(raw_lower)
    )


def implicit_measuring(raw_lower: str) -> bool:
    """Whether a query measures something: "the area of", "its perimeter", "how long"; not "how
    does x^2 + y^2 = 25 look"."""
    words = set(re.findall(r"[a-z]+", raw_lower))
    if words & {"look", "looks"}:
        words.discard("how")
    return bool(words & _IMPLICIT_MEASURE_WORDS or _IMPLICIT_MEASURE_RE.search(raw_lower))


def implicit_intent(raw_lower: str) -> Optional[str]:
    """What a query draws: "curve" for an equation in x and y that is not y = f(x) (x^2 + y^2 = 25,
    x = y^2, 2x + 3y = 6, x = 3 alone), "region" when it gives an inequality in y (y > 2x + 1)
    or in x next to region words (shade x > 2), else None. Solving, systems, intersections,
    derivatives, distributions, parametric, polar and piecewise queries are left alone."""
    raw_lower = re.sub(r"\s+equals\s+", " = ", raw_lower)
    words = set(re.findall(r"[a-z]+", raw_lower))
    if not words & _IMPLICIT_PICTURE_WORDS or words & _IMPLICIT_EXCLUDED_WORDS:
        return None
    if implicit_measuring(raw_lower) and not words & _DRAWING_VERBS:
        return None
    if re.search(r"\bp\s*\(|\b[xyr]\s*\(\s*[tθ]|\bθ|theta", raw_lower):
        return None
    relations = _relation_operands(raw_lower)
    if _is_vertical_line(raw_lower, relations, words):
        return "curve"
    has_equation = any(sign == "=" for _, sign, _ in relations)
    defines_function = bool(_FUNCTION_DEFINITION_RE.search(raw_lower)) and any(
        sign == "=" and re.fullmatch(r"y|[a-z]\(\s*x\s*\)", left) and not _Y_VARIABLE_RE.search(right)
        for left, sign, right in relations
    )
    region = curve = False
    for left, sign, right in relations:
        if not left or not right:
            continue
        both = f"{left} {sign} {right}"
        has_y = bool(_Y_VARIABLE_RE.search(left) or _Y_VARIABLE_RE.search(right))
        has_x = bool(_X_VARIABLE_RE.search(left) or _X_VARIABLE_RE.search(right))
        if sign != "=":
            if defines_function and re.fullmatch(r"[xy]", left) and re.fullmatch(r"-?[\d.]+", right):
                continue  # "plot y = x^2 - 4 and shade where y < 0": part of the function's area
            # x alone: a region when region words say so, or "graph -1 < x <= 2" with no
            # equation ("plot y = x^2 for x > 0" restricts a function's domain)
            if has_y or (has_x and (words & _REGION_WORDS or (words & _GRAPH_VERBS and not has_equation))):
                region = True
            continue
        if not has_y:
            continue
        explicit = re.fullmatch(r"y", left) and not _Y_VARIABLE_RE.search(right)
        if _NONLINEAR_Y_RE.search(both) or (has_x and not explicit and not re.fullmatch(r"[a-z]", right)):
            # "y = 3" or "x = 2, y = 5" name values, not curves
            curve = curve or not (re.fullmatch(r"[xy]", left) and re.fullmatch(r"-?[\d.]+", right))
    if region:
        return "region"
    if curve and "system" in words and not words & _GRAPH_VERBS:
        return None  # "the system 2x + 3y = 7, x - y = 4": equations to solve
    return "curve" if curve else None


def _is_vertical_line(raw_lower: str, relations: List[Tuple[str, str, str]], words: Set[str]) -> bool:
    """Whether a query draws a vertical line ("draw x = 3", "plot the vertical line x = -2 and
    call it v"): one relation x = number, a drawing verb, and no y or other math in the query."""
    if len(relations) != 1 or not words & _GRAPH_VERBS or _Y_VARIABLE_RE.search(raw_lower):
        return False
    left, sign, right = relations[0]
    return (
        sign == "="
        and left == "x"
        and re.fullmatch(r"-?\d+(?:\.\d+)?", right) is not None
        and not re.search(r"[\^(]", raw_lower)
    )


# "the normal to f at x = 2", "the normal of the parabola": a normal line, not a normal distribution.
_NORMAL_LINE_RE = re.compile(
    r"\bnormals?\s+(?:to\b|at\b|(?:of|for)\s+(?:[a-z]\b|the\s+(?:graph|curve|parabola|circle|ellipse|function)))"
)
# Hypothesis tests, confidence intervals and chi-squared tests (_inference_intent), matched on the
# lowercased raw query because the tokenizer drops one-letter words ("t-test", "p-value") and χ².
# A comparison of a parameter with a value: a symbol, or "differs from", "is at least", "has increased from".
_PARAMETER_COMPARISON = (
    r"(?:[<>=≠≤≥]|!=|\b(?:differs?|exceeds?|equals?|has|is)\b(?:\s+(?:greater|less|more|larger|bigger|smaller"
    r"|higher|lower|different|equal|not|at|least|most|above|below|over|under|than|to|from|or|increased"
    r"|decreased|changed|risen|fallen|exactly))*)\s*(?:[<>=≠≤≥]\s*)?"
)
_HYPOTHESIS_TEST_RE = re.compile(
    r"\b[tz][- ]?tests?\b|\bp[- ]?values?\b(?!\s+of\s+(?:these|the|those)\s+points)|\bhypothes[ie]s\b"
    r"|\bh[_ ]?0\s*(?::|=|is\b)|\bnull\s+h[_ ]?0\b|\bsignificance\s+(?:level|test)|\blevel\s+of\s+significance\b"
    r"|\bstatistically\s+significant|\bsignificant(?:ly)?\s+(?:at|different|difference|level)\b"
    r"|\breject(?:s|ed|ing)?\s+(?:the\s+)?(?:null|h[_ ]?0)\b"
    r"|\b(?:2-?)?samp[tz]test\b|\b[12]-?propztest\b|\bpaired\b[^.]*\btests?\b"
    r"|\b(?:one|two|1|2)[- ]?(?:sample|proportion|prop)s?\b[^.]*\btests?\b|\bproportion\s+tests?\b"
    r"|\btest(?:s|ed)?\s+(?:whether|if|that)\s+(?:the\s+)?(?:population\s+)?(?:means?|proportions?|averages?)\b"
    # "test whether p > 0.5" or "mu is 100": p compared with a proportion, mu with a number; not "p(x) = x^2 + 1",
    # "p and q", "P is at the midpoint of AB" or "p = 2 gives a convergent p-series".
    r"|\btest(?:s|ed)?\s+(?:whether|if|that)\s+(?:p\s*" + _PARAMETER_COMPARISON + r"(?:0?\.\d|[01](?![\d.])"
    r"|\d{1,2}(?:\.\d+)?\s*%)|(?:mu|μ)\s*" + _PARAMETER_COMPARISON + r"-?\.?\d)"
    r"|\bh[_ ]?[1a]\s*:"
    r"|\btest(?:s|ed)?\b(?:[^.;?]|\.\d)*(?:\balpha\b|α)\s*(?:=|of|level)?\s*0?\.\d|(?:\balpha\b|α)\s*=?\s*0?\.\d(?:[^.;?]|\.\d)*\btest"
    r"|\btest\s+(?:the\s+|this\s+)?claim\b|\b(?:evidence|claim)\s+that\s+(?:the\s+)?(?:population\s+)?(?:mean|proportion)"
    r"|\btest\b(?:[^.;?]|\.\d)*\bat\s+(?:the\s+)?\d+(?:\.\d+)?\s*%|\b(?:at|with)\s+(?:the\s+)?\d+(?:\.\d+)?\s*%\s+(?:significance\s+)?level"
)
_CHI_SQUARED_TEST_RE = re.compile(
    r"(?:χ²|χ2|\bchi[- ]?(?:squared?|sq|2)?)[- ]?(?:gof[- ]?)?(?:tests?\b|goodness\b)"
    r"|\bgoodness[- ]of[- ]fit\b|\bcontingency\b|\btests?\s+(?:of|for)\s+(?:independence|homogeneity)\b"
    r"|\bindependence\s+tests?\b|\bgof\b"
)
_CONFIDENCE_INTERVAL_RE = re.compile(
    r"\bconfidence\s+(?:intervals?|levels?|bounds?)\b|\bmargin\s+of\s+error\b|\b[tz]-?intervals?\b(?!\s*\[)"
    r"|\b[tz]\s+intervals?\b(?!\s*(?:[\[(]|-?\d|to\b|from\b))|\bci\s+(?:for|of)\b"
    r"|\b[12]-?propzint\b|\b(?:2-?)?samp[tz]int\b|\b\d+(?:\.\d+)?\s*%\s*(?:ci|intervals?|confiden)"
    r"|\binterval\s+estimates?\b"
)
# A p-value of a statistic already computed ("p-value for t = 2.1 with 15 df"): compute_distribution.
_STATISTIC_VALUE_RE = re.compile(
    r"(?:\b[tz]|\bchi[- ]?(?:squared?|sq|2)?|χ²|χ2)(?:\s*\(\s*\d+\s*\))?[- ]?(?:\s*(?:score|statistic|stat|value))?"
    r"\s*(?:=|\bis\b|\bof\b|\bequals\b)\s*-?\.?\d|\bstatistic\s+(?:of|is|=|equals)\s*-?\.?\d"
)
# A discrete distribution, P(X ...) or "the probability of 9 or more" named outright ("using the binomial
# distribution, is 15 or more heads significant?"): its exact tail is compute_distribution's, not a
# normal-approximation test.
_NAMED_DISTRIBUTION_RE = re.compile(
    r"\b(?:binomial|poisson)\b|\bgeometric\s+(?:distribution|random|probability|model)|\bp\s*\(\s*x\s*(?:[<>=≤≥]|!=)"
    r"|\bprobability\b[^.;?]*\b(?:or\s+(?:more|fewer|less)|at\s+(?:least|most))\b"
)
# A named distribution routes to compute_distribution only next to a test word ("geometric series" does not).
_INFERENCE_SIGNAL_RE = re.compile(r"significan|\bp[- ]?values?\b|\bh[_ ]?[01]\b|\bnull\b|\btest\b|\balpha\b|α")
_STATISTIC_P_VALUE_RE = re.compile(r"\bp[- ]?values?\b|\bcritical\s+values?\b")
# "critical value of t with 5 df", "z* for 90% confidence": a quantile, also without a statistic's value.
_CRITICAL_VALUE_RE = re.compile(
    r"\bcritical\s+(?:[tz]\s+|chi[- ]?squared?\s+)?values?\b|\b[tz]\s*\*(?!\s*[\d(.])(?!\s*[a-z]\b)|\bwhat\s+[tz](?:\s+value)?\s+gives\b"
)
# A critical value is a statistics question only next to one of these ("critical values of f" is calculus).
_CRITICAL_CONTEXT_RE = re.compile(
    r"confiden|\balpha\b|α|\bdf\b|degrees?\s+of\s+freedom|significan|\d\s*%|\b(?:one|two|left|right|upper|lower)[- ]tail"
)
# Statistics words that keep a test or interval next to function notation ("the p-value of a t test, with y = ..." data).
_STATISTICS_CONTEXT_RE = re.compile(
    r"\bp[- ]?values?\b|\bhypothes[ie]s\b|\bh[_ ]?[01a]\b|\bnull\b|\b[tz][- ]?tests?\b|\bmeans?\b|\bproportions?\b"
    r"|\bsamples?\b|significan|\bconfidence\b|\bmargin\s+of\s+error\b|\bci\b"
)
_FUNCTION_CONTEXT_RE = re.compile(r"\b[a-z]\(\s*[a-z]\s*\)|\by\s*=|\bfunction\b")
# Values named like a variable ("x = 5, 6, 7 and y = 6, 7, 9", "y = [3, 5]", "y = {3, 5}", "y = 52, s = 6"):
# data, not a function.
_DATA_VALUES_RE = re.compile(r"\b[a-z]\s*=\s*(?:[\[{(]|c\()?\s*-?(?:\d+(?:\.\d+)?|\.\d+)\s*(?:[,;\]})]|\s+-?\.?\d|$)")
_TEST_WORD_RE = re.compile(r"\btest(?:s|ed|ing)?\b|\bp[- ]?values?\b|\bhypothes[ie]s\b")
# A picture of a distribution ("shade the p-value on a normal curve") is plot_distribution's.
_DISTRIBUTION_PICTURE_WORDS = frozenset({"distribution", "curve", "normal", "bell", "gaussian", "density"})
# Words that make "test" a statistics request even without a test pattern.
_SAMPLE_WORDS = frozenset({"mean", "means", "proportion", "proportions", "sample", "samples", "population", "sigma"})
# A test or interval of a regression slope, intercept or correlation (LinRegTTest, LinRegTInt) is out of
# scope: those requests stay with fit_regression and compute_descriptive_statistics.
_REGRESSION_WORDS = frozenset(
    {"regression", "slope", "intercept", "fit", "fitting", "correlation", "correlated", "correlate"}
)
# Sample-size planning ("how large a sample for a margin of error of 3") is not an interval.
_SAMPLE_SIZE_RE = re.compile(
    r"\b(?:what|which|minimum|smallest|required|needed)\s+sample\s+size\b|\bsample\s+size\s+(?:is\s+)?(?:needed|required)\b"
    r"|\bhow\s+(?:large|big)\s+(?:a\s+|the\s+)?sample\b|\bhow\s+many\b[^.?]*\b(?:surveyed|sampled|needed|required)\b"
)
# Summary figures, or a normal-approximation test asked by name, that make a named binomial question a
# test of data after all ("a sample of 30", "test whether the mean is 10" stay exact tails).
_SAMPLE_SUMMARY_WORDS = frozenset({"sd", "sigma", "approximation"})
_Z_TEST_RE = re.compile(r"\bz[- ]?tests?\b|\b1-?propztest\b|\bstandard\s+deviation\b")
# Words that ask for the test suite even next to a test word.
_TEST_SUITE_WORDS = frozenset({"run", "suite", "client", "server", "unit", "brython"})
_FUNCTION_NAME_WORDS = frozenset({"sin", "cos", "exp", "ln", "log", "squared", "cubed"})
_FUNCTION_EQUATION_RE = re.compile(r"\b[a-z]\(\s*[a-z]\s*\)|[=^]")
_PIECEWISE_RE = re.compile(r"for\s+x\s*[<>]|when\s+x\s*[<>]|x\s*>=|x\s*<=")
# An inequality sign: <, >, <=, >=, ≤, ≥, but not the arrow of "x->2"
_INEQUALITY_SIGN_RE = re.compile(r"[<≤≥]|(?<!-)>")
# Words that ask for the solution set of an inequality, and words that ask for something else,
# which an inequality only qualifies: drawing it, or another operation on x in a range ("the
# area under x^2 for 0 < x < 2", "the derivative of f(x) = x^2 when x > 0")
_INEQUALITY_SOLVE_WORDS = frozenset({"solve", "find", "which", "when"})
_INEQUALITY_OTHER_WORDS = frozenset(
    {"shade", "shaded", "shading", "graph", "plot", "draw", "sketch", "region", "piecewise", "rules"}
    | {"area", "integral", "integrate", "integration", "derivative", "derive", "differentiate"}
    | {"maximum", "minimum", "max", "min", "extrema", "extremum", "limit", "probability", "probabilities"}
    | {"normal", "distribution", "distributions", "distance", "distances"}
    | {"mean", "median", "mode", "average", "deviation", "variance", "statistics", "regression"}
    | {"angle", "angles", "length", "lengths", "segment", "segments", "perimeter", "triangle", "triangles"}
    | {"point", "points", "polygon", "polygons"}
)
# "P(X > 2)": a probability, whose condition is not an inequality to solve
_PROBABILITY_CALL_RE = re.compile(r"(?<![a-z0-9_])p\s*\(")
# "AB > BC": a relation between two named objects (lengths), not an inequality in x
_NAMES_RELATION_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Z][A-Z0-9]*\s*(?:<=|>=|<|>|≤|≥)\s*[A-Z][A-Z0-9]*(?![A-Za-z0-9_])")
# "when x < 0 what is |x|": a value asked under a condition on x
# Polar curves r(θ): their names, nouns that make "polar" a curve, the "r =" / "r(θ) =" / "r^2 ="
# that starts one, and words that make "r = ..., θ = ..." a point or a conversion instead
_POLAR_CURVE_NAMES = frozenset({"cardioid", "cardioids", "limacon", "limaçon", "lemniscate", "lemniscates"})
_POLAR_CURVE_NOUNS = frozenset(
    {"curve", "curves", "plot", "plots", "equation", "function", "functions", "rose", "spiral"}
)
_POLAR_CURVE_RE = re.compile(r"(?:^|[^a-z0-9_])r\s*(?:\(\s*(?:θ|theta)\s*\))?\s*(?:\^\s*2\s*)?=(?!=)")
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
_POLAR_EDIT_WORDS = frozenset(
    {"change", "update", "edit", "set", "recolor", "recolour", "extend", "range", "make", "color", "colour"}
    | {"red", "blue", "green", "orange", "purple", "black", "yellow", "pink", "gray", "grey", "brown"}
)
# Verbs that only edit: "update two cardioids", "change the polar plot"
_POLAR_UPDATE_VERBS = frozenset({"update", "change", "edit", "modify", "recolor", "recolour", "extend"})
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

# -- Parameters (sliders) --
_SLIDER_WORDS = frozenset({"slider", "sliders"})
_ANIMATION_WORDS = frozenset({"animate", "animates", "animation", "animations", "animating", "animated"})
# "sweep a from 0 to 5" animates; "an arc sweeping 90 degrees" is an arc's angle
_SWEEP_WORDS = frozenset({"sweep", "sweeps", "sweeping"})
_SWEEP_OTHER_CONTEXT = frozenset(
    {"arc", "arcs", "sector", "sectors", "angle", "angles", "degree", "degrees", "radian", "radians", "wedge"}
)
_PARAMETER_WORDS = frozenset({"parameter", "parameters"})
# Where "parameter" means a distribution's, a fitted model's, a population's or a parametric
# curve's numbers, not a slider
_OTHER_PARAMETER_CONTEXT = (
    _DISTRIBUTION_NAME_WORDS
    | _AMBIGUOUS_DISTRIBUTION_WORDS
    | {"distribution", "distributions", "mean", "sigma", "mu", "lambda", "population", "estimate", "estimator"}
    | {"confidence", "hypothesis", "test", "fit", "fitted", "fitting", "regression", "model", "parametric"}
)
# A parameter's name: one lowercase letter (not a variable, e or i), optionally with a digit or
# _digit, or a Greek letter other than θ. r and t are parameter names too, but in
# "<name> goes from" t, n and k are usually a curve's or a sequence's variable, so that form
# uses the narrower name.
_RANGED_PARAMETER_NAME = r"(?:[abcdfghlmo-qsuvwzα-ηι-ωΑ-ΗΙ-Ω](?:_?\d)?)"
_PARAMETER_NAME = r"(?:[abcdfghk-wzα-ηι-ωΑ-ΗΙ-Ω](?:_?\d)?)"
# The same without f, g and h, which usually name functions
_UNFUNCTION_PARAMETER_NAME = r"(?:[abcdk-wzα-ηι-ωΑ-ΗΙ-Ω](?:_?\d)?)"
# A value: a number or pi, optionally times or over another ("pi/2", "1/2", "2*pi")
_PARAMETER_VALUE = r"-?(?i:\d+\.?\d*|\.\d+|pi|π)(?:\s*[*/]\s*(?i:\d+\.?\d*|\.\d+|pi|π))*"
# "set a to 3", "let k = 7", "change the value of a to 4", "reset parameter a to 0": a value
# and nothing more ("change f to x^2 + 1" redefines a function)
_PARAMETER_ASSIGNMENT_RE = re.compile(
    r"^\s*(?i:set|let|make|put|change|increase|decrease|reset|update)\s+(?i:the\s+)?"
    r"(?i:(?:value\s+of|parameter|slider)\s+)?" + _PARAMETER_NAME + r"(?:'s\s+value)?\s*(?i:=|\bto\b|\bat\b)"
    r"\s*" + _PARAMETER_VALUE + r"\s*(?i:please\s*)?(?i:$|[,;.!]|\band\b|\bthen\b)"
)
# "set the range of a from -5 to 5", "set the step of k to 0.5", "make the max of a 10"
_PARAMETER_SETTING_RE = re.compile(
    r"^\s*(?i:set|change|make|update|give)\s+(?i:the\s+)?(?i:range|min|max|minimum|maximum|step|limits?)\s+"
    r"(?i:of|for)\s+(?i:(?:the\s+)?(?:parameter|slider)\s+)?" + _UNFUNCTION_PARAMETER_NAME + r"\b"
)
# "a = 3", "now k = 0.5": a lone assignment of a value
_BARE_ASSIGNMENT_RE = re.compile(
    r"^\s*(?i:now\s+|and\s+)?" + _UNFUNCTION_PARAMETER_NAME + r"\s*=\s*" + _PARAMETER_VALUE + r"\s*[.!]?\s*$"
)
# "delete a", "remove the slider k" (f, g and h are usually functions)
_PARAMETER_DELETE_RE = re.compile(
    r"^\s*(?i:delete|remove|erase|drop)\s+(?i:the\s+)?(?i:(?:parameter|slider)\s+)?"
    + _UNFUNCTION_PARAMETER_NAME
    + r"\s*$"
)
# A curve's parameter, not a slider: "with parameter t from 0 to 2pi", "(cos t, sin 2t)",
# "the curve parameters", "the parameter of the cycloid"
_CURVE_PARAMETER_RE = re.compile(
    r"\bparameters?\s+(?:t|θ|theta)\b"
    r"|\([^()]*\bt\b[^()]*,[^()]*\bt\b[^()]*\)"
    r"|\b(?:curves?|cycloid|helix|lissajous|spiral|path)\b[^.;]*\bparameters?\b"
    r"|\bparameters?\b[^.;]*\b(?:curves?|cycloid|helix|lissajous|spiral|path)\b"
)
_PARAMETER_TOOLS = ("set_parameter", "animate_parameter", "delete_parameter")
_DELETE_WORDS = frozenset({"delete", "remove", "erase", "drop", "rid"})
# "n goes from 1 to 10" in a sum or a sequence is an index, not a slider
_RANGE_OTHER_CONTEXT = frozenset(
    {"sum", "summation", "series", "sequence", "sequences", "integral", "integrate", "limit", "product", "cobweb"}
    | {"term", "terms", "iterate", "iterates", "iteration", "iterations", "orbit", "recursion", "recursive"}
)
# "vary a from 0 to 1", "as a varies from -2 to 2", "let a run from -3 to 3", "slide a from 1 to 3"
_PARAMETER_RANGE_RE = re.compile(
    r"(?:\b(?i:vary|slide|move|play)\s+" + _PARAMETER_NAME + r"\s+(?i:from)\b)"
    r"|(?:\b" + _RANGED_PARAMETER_NAME + r"\s+(?i:varies|vary|goes|go|runs|run|moves|changes)\s+(?i:from)\b)"
)
# "play a", "play the slider", "pause a", "stop the animation"
_PLAY_RE = re.compile(
    r"^\s*(?i:play|pause|resume)\s+(?i:the\s+)?(?i:slider\s+|parameter\s+)?" + _PARAMETER_NAME + r"\s*$"
)
_STOP_ANIMATION_RE = re.compile(r"\b(?:stop|pause|halt|end)\b")
# "bounce a between 0 and 5", "make k go back and forth"
_BOUNCE_RE = re.compile(
    r"\b(?:bounce|oscillate|swing)\s+(?:the\s+)?(?:slider\s+|parameter\s+)?" + _PARAMETER_NAME + r"\b"
    r"|\bback\s+and\s+forth\b"
)

# x(t) = ... or x = ... t ...: a curve given by x and y in t
_PARAMETRIC_RE = re.compile(r"\bx\s*\(\s*t\s*\)|\bx\s*=[^,;]*\bt\b")
_PARAMETRIC_Y_RE = re.compile(r"\by\s*\(\s*t\s*\)|\by\s*=[^,;]*\bt\b")
_VALUE_QUESTION_WORDS = frozenset({"what", "whats"})


def _names_new_polar_curve(raw_lower: str) -> bool:
    """Whether the query asks for a new curve ("make a cardioid"), not one already drawn."""
    new = _NEW_POLAR_CURVE_RE.search(raw_lower)
    if new is None:
        return False
    existing = _EXISTING_POLAR_CURVE_RE.search(raw_lower)
    # "make the cardioid a red curve" names the drawn one first
    return existing is None or new.start() < existing.start()


# "f(x) = x for x < 0 ...", "the function is -x when x < 0": a function defined by cases
_DEFINES_FUNCTION_WORDS = frozenset({"function", "define", "defined"})
# Shapes, charts and other drawables a query can "graph" with an equation or coordinates
# ("graph the circle x^2 + y^2 = 4", "graph the point A = (2, 3)"): not a function plot.
# "line" is left out: "graph the line y = 2x + 1" is a function.
_NOT_A_FUNCTION_WORDS = frozenset(
    {"point", "points", "vector", "vectors", "segment", "segments", "ray", "triangle", "triangles"}
    | {"polygon", "polygons", "rectangle", "square", "quadrilateral", "pentagon", "hexagon"}
    | {"circle", "circles", "ellipse", "ellipses", "arc", "arcs", "angle", "angles", "label", "labels"}
    | {"bar", "bars", "chart", "histogram", "distribution", "scatter", "data", "regression"}
    | {"scatterplot", "box", "boxplot", "whisker", "whiskers", "bins"}
    | {"parametric", "polar", "edge", "edges", "node", "nodes"}
    | {"sequence", "sequences", "cobweb", "cobwebs", "orbit", "orbits", "recursion", "recurrence", "recursive"}
)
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
# The step checker: "check my steps", "which step of this derivation is wrong", "is x^2 - 1
# equivalent to (x-1)(x+1)?", "did I make a mistake going from (a+b)^2 to a^2 + b^2?".
# Shapes, constructions, graphs, units and fractions keep their own tools ("is triangle ABC
# equivalent to DEF?", "follow these steps to construct ...", "the equivalent of 5 miles in
# km", "equivalent fractions of 1/2").
_DERIVATION_WORDS = frozenset({"derivation", "derivations"})
_STEP_WORDS = frozenset({"step", "steps", "algebra", "simplification"})
# Said only of a derivation to check: "my steps", "my working", "which step is wrong" (not
# "the plot is not working")
_OWN_STEPS_RE = re.compile(
    r"\b(?:my|your)\s+(?:steps?|working|workings|algebra|simplification|derivation)\b"
    r"|\bworkings\b|\b(?:the|of)\s+working\b|\bwhich\s+step\b"
)
# Another operation named in the query: "plot the function step by step and check" plots,
# "compute the mean step by step and verify" computes
_OTHER_OPERATION_WORDS = frozenset(
    {"plot", "plots", "plotting", "draw", "drawing", "sketch", "shade", "shading", "zoom", "undo", "redo"}
    | {"evaluate", "evaluating", "compute", "computing", "calculate", "calculating", "solve", "solving"}
    | {"integral", "integrals", "integrate", "integrating", "integration", "derivative", "derivatives"}
    | {"differentiate", "differentiating", "limit", "limits", "expand", "factor", "convert", "tangent"}
    | {"mean", "median", "mode", "average", "statistics", "regression", "distribution", "area"}
)
_STEP_CHECK_WORDS = frozenset(
    {"check", "checking", "verify", "verifying", "wrong", "mistake", "mistakes", "error", "errors"}
    | {"correct", "valid", "follow", "follows", "right"}
)
_EQUIVALENCE_WORDS = frozenset({"equivalent", "equivalence"})
_MISTAKE_WORDS = frozenset({"mistake", "mistakes", "wrong", "error"})
_FROM_TO_RE = re.compile(r"\bfrom\b.+\bto\b")
_MATH_NOTATION_RE = re.compile(r"[\^*/(]")
_NOT_STEP_WORDS = frozenset(
    {"triangle", "triangles", "polygon", "polygons", "rectangle", "square", "quadrilateral", "circle", "circles"}
    | {"segment", "segments", "line", "lines", "vector", "vectors", "angle", "angles", "point", "points"}
    | {"construct", "construction", "constructions", "congruent", "similar", "shape", "shapes"}
    | {"graph", "graphs", "vertex", "vertices", "edge", "edges", "node", "nodes"}
    | {"unit", "units", "miles", "km", "kilometers", "meters", "inches", "feet", "celsius", "fahrenheit"}
    | {"fraction", "fractions"}
)
# Partial fractions: "partial fractions of 2/(x^2-1)", "decompose 1/(x(x+1)) into fractions".
_PARTIAL_FRACTION_WORDS = frozenset({"partial", "decompose", "decomposition", "decomposing"})
# Taylor polynomials: "Taylor polynomial of e^x at 0", "Maclaurin series of sin(x)", "the
# power series of 1/(1-x)", "a polynomial approximation of cos(x) near 0"; "does the series
# of 1/n^2 converge?" is a convergence test.
# "write 2/(x^2-1) as a sum of simpler fractions"
_SIMPLER_FRACTIONS_RE = re.compile(r"\bsum of (?:simpler |partial )?fractions\b")
_TAYLOR_WORDS = frozenset({"taylor", "maclaurin"})
_TAYLOR_PHRASE_RE = re.compile(
    r"\bpower series\b|\bseries expansion\b|\b(?:expand|write|express)\b.*\b(?:in|into|as) a series\b"
    r"|\bapproximating polynomial\b|\bpolynomial approximation\b|\b(?:quadratic|cubic) approximation\b"
    r"|\bapproximat\w*\b.*\b(?:with|by) a polynomial\b"
    r"|\blineari[sz](?:ation|e)\b|\blinear approximation\b.*\b(?:near|at|around)\b"
)
# d/dx, d/dt (the tokens split it into d and dx)
_D_BY_D_RE = re.compile(r"\bd/d[a-z]\b")
_CONVERGENCE_WORDS = frozenset({"converge", "converges", "convergent", "convergence", "diverge", "diverges"})
# Closed forms of sums come from simplify(summation(...)): "a closed form for the sum of k^2
# from 1 to n", "the sum of 1/k^2 from 1 to infinity", "does the series of 1/n^2 converge";
# not a sum of numbers ("add up 1 to 100", "the sum of the data") and not a bare "sigma",
# which is also a normal distribution's ("sigma 1, shade from 0 to infinity").
_SUM_WORDS = frozenset({"sum", "sums", "summation", "series"})
_SUM_PHRASE_RE = re.compile(
    r"\bclosed[- ]form\b|\bformula\b|\bto (?:n|infinity)\b|\binfinite\b|\bgeometric\b|\bsigma notation\b"
)
_NOT_SUM_WORDS = frozenset(
    {"data", "dataset", "values", "list", "mean", "average", "statistics", "taylor", "maclaurin"}
)
# Point names such as A, B or A' in the query as typed; "connect A and B" needs two of
# them (the pronoun "I" is not one).
_POINT_NAME_RE = re.compile(r"\b[A-Z]'*(?![\w'])")

# ---------------------------------------------------------------------------
# Result cache
# ---------------------------------------------------------------------------
CACHE_TTL = 300  # seconds
CACHE_MAX_SIZE = 100

_search_cache: Dict[str, Tuple[float, List[FunctionDefinition]]] = {}


def _cache_get(key: str) -> Optional[List[FunctionDefinition]]:
    entry = _search_cache.get(key)
    if entry is None:
        return None
    ts, results = entry
    if time.monotonic() - ts > CACHE_TTL:
        _search_cache.pop(key, None)
        return None
    return results


def _cache_put(key: str, results: List[FunctionDefinition]) -> None:
    # Evict oldest if at capacity
    if len(_search_cache) >= CACHE_MAX_SIZE and key not in _search_cache:
        oldest_key = min(_search_cache, key=lambda k: _search_cache[k][0])
        _search_cache.pop(oldest_key, None)
    _search_cache[key] = (time.monotonic(), results)


def configured_search_mode() -> str:
    """The ``TOOL_SEARCH_MODE`` the service uses: ``local``, ``api`` or ``hybrid`` (the default).

    Any other value searches locally, as ``search_tools`` treats it.
    """
    mode = os.getenv("TOOL_SEARCH_MODE", "hybrid").strip().lower()
    return mode if mode in ("api", "hybrid") else "local"


def clear_search_cache() -> None:
    """Clear the search result cache."""
    _search_cache.clear()


# ---------------------------------------------------------------------------
# Tool category registry
# ---------------------------------------------------------------------------


class CategoryEntry(TypedDict):
    tools: List[str]
    keywords: List[str]


TOOL_CATEGORIES: Dict[str, CategoryEntry] = {
    "geometry_create": {
        "tools": [
            "create_point",
            "create_segment",
            "create_vector",
            "create_polygon",
            "create_circle",
            "create_circle_arc",
            "create_ellipse",
            "create_label",
            "create_angle",
        ],
        "keywords": [
            "create",
            "draw",
            "make",
            "add",
            "place",
            "put",
            "construct",
            "point",
            "segment",
            "vector",
            "polygon",
            "triangle",
            "rectangle",
            "circle",
            "ellipse",
            "arc",
            "label",
            "angle",
            "line",
        ],
    },
    "geometry_delete": {
        "tools": [
            "delete_point",
            "delete_segment",
            "delete_vector",
            "delete_polygon",
            "delete_circle",
            "delete_circle_arc",
            "delete_ellipse",
            "delete_label",
            "delete_angle",
        ],
        "keywords": [
            "delete",
            "remove",
            "erase",
            "destroy",
            "rid",
        ],
    },
    "geometry_update": {
        "tools": [
            "update_point",
            "update_segment",
            "update_vector",
            "update_polygon",
            "update_circle",
            "update_circle_arc",
            "update_ellipse",
            "update_label",
            "update_angle",
        ],
        "keywords": [
            "update",
            "change",
            "modify",
            "edit",
            "rename",
            "resize",
            "set",
            "recolor",
            "reposition",
        ],
    },
    "constructions": {
        "tools": [
            "construct_midpoint",
            "construct_perpendicular_bisector",
            "construct_perpendicular_from_point",
            "construct_angle_bisector",
            "construct_parallel_line",
            "construct_circumcircle",
            "construct_incircle",
        ],
        "keywords": [
            "midpoint",
            "bisector",
            "perpendicular",
            "parallel",
            "circumcircle",
            "incircle",
            "construct",
            "bisect",
            "inscribed",
            "circumscribed",
        ],
    },
    "functions_plots": {
        "tools": [
            "draw_function",
            "delete_function",
            "update_function",
            "draw_piecewise_function",
            "delete_piecewise_function",
            "update_piecewise_function",
            "draw_parametric_function",
            "delete_parametric_function",
            "update_parametric_function",
            "draw_polar_function",
            "delete_polar_function",
            "update_polar_function",
            "draw_tangent_line",
            "draw_normal_line",
            "find_function_features",
        ],
        "keywords": [
            "function",
            "plot",
            "curve",
            "equation",
            "parametric",
            "piecewise",
            "tangent",
            "normal",
            "y=",
            "f(x)",
            "parabola",
            "sine",
            "cosine",
            "exponential",
            "logarithm",
            "polynomial",
            "lissajous",
            "spiral",
            "cardioid",
            "limacon",
            "lemniscate",
            "rose",
            "extrema",
            "extremum",
            "maxima",
            "minima",
            "zeros",
        ],
    },
    "math": {
        "tools": [
            "evaluate_expression",
            "evaluate_linear_algebra_expression",
            "convert",
            "limit",
            "derive",
            "integrate",
            "numeric_integrate",
            "simplify",
            "expand",
            "factor",
            "solve",
            "solve_system_of_equations",
            "solve_numeric",
            "check_steps",
            "taylor_polynomial",
            "arc_length",
        ],
        "keywords": [
            "calculate",
            "evaluate",
            "solve",
            "derivative",
            "integral",
            "integrate",
            "simplify",
            "factor",
            "expand",
            "limit",
            "differentiate",
            "calculus",
            "algebra",
            "expression",
            "equation",
            "compute",
            "math",
            "formula",
            "linear",
            "matrix",
            "determinant",
            "eigenvalue",
            "inverse",
            "numeric",
            "numerical",
            "system",
            "simultaneous",
            "find",
            "root",
            "roots",
            "reduce",
            "multiply",
            "taylor",
            "maclaurin",
        ],
    },
    "statistics": {
        "tools": [
            "plot_distribution",
            "plot_bars",
            "plot_histogram",
            "plot_box",
            "plot_scatter",
            "delete_plot",
            "fit_regression",
            "compute_descriptive_statistics",
            "compute_distribution",
            "hypothesis_test",
            "confidence_interval",
            "chi_squared_test",
        ],
        "keywords": [
            "statistics",
            "distribution",
            "bar",
            "chart",
            "mean",
            "median",
            "regression",
            "histogram",
            "normal",
            "gaussian",
            "standard",
            "deviation",
            "stdev",
            "quartile",
            "percentile",
            "probability",
            "bell",
            "discrete",
            "continuous",
            "frequency",
            "binomial",
            "poisson",
            "quantile",
            "descriptive",
            "stats",
            "average",
            "variance",
            # The verb "correlate" is left to the intent boost, which skips graph theory and matrices
            "correlation",
            "covariance",
            "pearson",
            "bins",
            "boxplot",
            "whisker",
            "whiskers",
            "outlier",
            "outliers",
            "scatter",
            "scatterplot",
        ],
    },
    "sequences": {
        "tools": ["plot_sequence", "plot_cobweb", "delete_plot"],
        # Only the unambiguous words: "sequence", "iterate" and "orbit" also name sequences of
        # actions, graph traversals and objects, so _boost_sequence_tools weighs them instead.
        "keywords": ["cobweb", "cobwebs"],
    },
    "graph_theory": {
        "tools": [
            "generate_graph",
            "delete_graph",
            "analyze_graph",
        ],
        "keywords": [
            "graph",
            "tree",
            "dag",
            "vertex",
            "vertices",
            "edge",
            "nodes",
            "node",
            "shortest",
            "path",
            "bfs",
            "dfs",
            "mst",
            "topological",
            "sort",
            "spanning",
            "adjacency",
            "directed",
            "undirected",
            "weighted",
            "network",
        ],
    },
    "canvas": {
        "tools": [
            "zoom",
            "clear_canvas",
            "reset_canvas",
            "set_coordinate_system",
            "set_grid_visible",
            "get_current_canvas_state",
            "run_tests",
            "undo",
            "redo",
        ],
        "keywords": [
            "zoom",
            "canvas",
            "grid",
            "coordinate",
            "reset",
            "clear",
            "view",
            "axes",
            "viewport",
            "pan",
            "fit",
            "undo",
            "redo",
            "state",
            "polar",
            "cartesian",
            "wipe",
            "clean",
            "fresh",
            "oops",
            "back",
            "revert",
        ],
    },
    "workspace": {
        "tools": [
            "save_workspace",
            "load_workspace",
            "list_workspaces",
            "delete_workspace",
        ],
        "keywords": [
            "workspace",
            "save",
            "load",
            "export",
            "import",
            "project",
            "session",
            "open",
            "restore",
            "persist",
            "store",
            "inventory",
            "available",
        ],
    },
    "transforms": {
        "tools": [
            "translate_object",
            "rotate_object",
            "reflect_object",
            "scale_object",
            "shear_object",
        ],
        "keywords": [
            "translate",
            "rotate",
            "reflect",
            "mirror",
            "scale",
            "shear",
            "transform",
            "move",
            "shift",
            "flip",
            "enlarge",
            "shrink",
            "stretch",
            "turn",
            "spin",
            "slide",
            "twice",
            "double",
            "bigger",
            "smaller",
            "larger",
        ],
    },
    "implicit": {
        "tools": [
            "draw_implicit_curve",
            "delete_implicit_curve",
            "update_implicit_curve",
            "shade_inequality",
        ],
        "keywords": ["inequality", "inequalities", "feasible"],
    },
    "areas": {
        "tools": [
            "create_colored_area",
            "create_region_colored_area",
            "delete_colored_area",
            "update_colored_area",
            "calculate_area",
        ],
        "keywords": [
            "area",
            "shade",
            "region",
            "color",
            "fill",
            "highlight",
            "between",
            "under",
            "above",
            "bounded",
        ],
    },
    "inspection": {
        "tools": ["inspect_relation", "find_intersections"],
        "keywords": [
            "inspect",
            "relation",
            "check",
            "verify",
            "collinear",
            "concurrent",
            "tangent",
            "congruent",
            "similar",
            "relationship",
            "distance",
            "measure",
            "intersection",
        ],
    },
    "parameters": {
        "tools": ["set_parameter", "animate_parameter", "delete_parameter"],
        # "parameter(s)" counts through _boost_parameter_tools, outside other senses of the word
        "keywords": ["slider", "sliders", "animate", "animation", "animating", "animated"],
    },
    "coordinates": {
        "tools": [
            "set_coordinate_system",
            "convert_coordinates",
        ],
        "keywords": [
            "polar",
            "cartesian",
            "coordinate",
            "system",
            "convert",
            "cylindrical",
            "spherical",
        ],
    },
}

# ---------------------------------------------------------------------------
# Inverted indices — built once at module load time
# ---------------------------------------------------------------------------

# token -> list of tool names whose *name* contains the token
_TOOL_NAME_INDEX: Dict[str, List[str]] = defaultdict(list)

# token -> list of tool names whose *description* contains the token
_TOOL_DESC_INDEX: Dict[str, List[str]] = defaultdict(list)

# keyword -> list of category names
_CATEGORY_KEYWORD_INDEX: Dict[str, List[str]] = defaultdict(list)

# tool_name -> FunctionDefinition (fast lookup)
_TOOL_BY_NAME: Dict[str, FunctionDefinition] = {}

# Set of all searchable tool names
_ALL_TOOL_NAMES: frozenset[str] = frozenset()


def _build_indices() -> None:
    """Populate inverted indices from FUNCTIONS and TOOL_CATEGORIES."""
    global _ALL_TOOL_NAMES

    names: List[str] = []
    for tool in FUNCTIONS:
        func = tool.get("function", {})
        name = func.get("name", "")
        if not name:
            continue
        # Always register in the name lookup (used by get_tool_by_name)
        _TOOL_BY_NAME[name] = tool

        # Skip meta-tools for search indices
        if name in EXCLUDED_FROM_SEARCH:
            continue

        names.append(name)

        # Index name tokens
        name_tokens = name.lower().replace("_", " ").split()
        for token in name_tokens:
            if token and len(token) > 1:
                _TOOL_NAME_INDEX[token].append(name)

        # Index description tokens
        description = func.get("description", "")
        desc_tokens = set(re.findall(r"[a-z0-9]+", description.lower()))
        for token in desc_tokens:
            if len(token) > 1:
                _TOOL_DESC_INDEX[token].append(name)

    _ALL_TOOL_NAMES = frozenset(names)

    # Build category keyword index
    for cat_name, cat_entry in TOOL_CATEGORIES.items():
        for keyword in cat_entry["keywords"]:
            _CATEGORY_KEYWORD_INDEX[keyword.lower()].append(cat_name)


_build_indices()

# Confidence threshold for hybrid mode
CONFIDENCE_THRESHOLD = 6.0

# Every loaded tool's schema is sent with each later request, so a search returns at
# most MAX_SEARCH_RESULTS tools, and local search leaves out matches scoring below
# RELATIVE_SCORE_CUTOFF of the leading match (generic verbs like "create" or "draw" give
# every create_*/draw_* tool a weak score that would otherwise fill the list).
DEFAULT_SEARCH_RESULTS = 5
MAX_SEARCH_RESULTS = 6
RELATIVE_SCORE_CUTOFF = 0.3

# Action-verb to tool-name prefix mapping
_ACTION_VERB_MAP: Dict[str, str] = {
    "create": "create_",
    "draw": "draw_",
    "make": "create_",
    "add": "create_",
    "delete": "delete_",
    "remove": "delete_",
    "erase": "delete_",
    "update": "update_",
    "change": "update_",
    "modify": "update_",
    "edit": "update_",
    "construct": "construct_",
    "plot": "draw_",
    "slide": "translate_",
}


class ToolSearchService:
    """Service for tool discovery via local keyword matching or AI-powered search.

    The search mode is controlled by the ``TOOL_SEARCH_MODE`` environment variable.
    """

    # System prompt for tool selection (used in API mode)
    TOOL_SELECTOR_PROMPT = """You are a tool selector. Given a user's description of what they want to accomplish, select the most relevant tools from the list below. Return ONLY a JSON array of tool names, ordered by relevance (most relevant first).

Available tools:
{tool_descriptions}

User query: "{query}"

Return a JSON array of up to {max_results} tool names. Example: ["create_circle", "create_point"]"""
    _STOPWORDS = frozenset(
        {
            "a",
            "an",
            "and",
            "are",
            "as",
            "at",
            "be",
            "by",
            "for",
            "from",
            "how",
            "i",
            "if",
            "in",
            "is",
            "it",
            "me",
            "of",
            "on",
            "or",
            "please",
            "the",
            "to",
            "up",
            "with",
            "you",
        }
    )

    def __init__(
        self,
        client: Optional[OpenAI] = None,
        default_model: Optional[AIModel] = None,
    ) -> None:
        """Initialize the tool search service.

        Args:
            client: Optional OpenAI-compatible client. If not provided, creates
                one only when API mode is actually needed.
            default_model: Optional default model to use for API-based search.
        """
        self._client = client
        self._client_initialized = client is not None
        # Without a supplied client the service builds its own for api.openai.com.
        self._client_supplied = client is not None
        self.default_model = default_model
        self.last_error: Optional[str] = None
        self._last_local_top_score: float = 0.0

    @property
    def client(self) -> OpenAI:
        """Lazily initialize the OpenAI client on first access."""
        if not self._client_initialized:
            api_key = self._initialize_api_key()
            self._client = OpenAI(api_key=api_key)
            self._client_initialized = True
        assert self._client is not None
        return self._client

    @client.setter
    def client(self, value: OpenAI) -> None:
        self._client = value
        self._client_initialized = True
        self._client_supplied = True

    @staticmethod
    def _initialize_api_key() -> str:
        """Initialize the OpenAI API key from environment or .env file."""
        return get_api_key("OPENAI_API_KEY")

    @staticmethod
    def get_all_tools() -> List[FunctionDefinition]:
        """Get all available tool definitions."""
        return list(FUNCTIONS)

    @staticmethod
    def build_tool_descriptions(exclude_meta_tools: bool = True) -> str:
        """Build a compact string of all tool names and descriptions.

        Args:
            exclude_meta_tools: If True, excludes meta-tools like search_tools.

        Returns:
            Formatted string with tool names and descriptions.
        """
        lines: List[str] = []
        for tool in FUNCTIONS:
            func = tool.get("function", {})
            name = func.get("name", "unknown")
            # Skip meta-tools to avoid recursive suggestions
            if exclude_meta_tools and name in EXCLUDED_FROM_SEARCH:
                continue
            description = func.get("description", "No description")
            # Truncate long descriptions for the prompt
            if len(description) > 150:
                description = description[:147] + "..."
            lines.append(f"- {name}: {description}")
        return "\n".join(lines)

    @staticmethod
    def get_tool_by_name(name: str) -> Optional[FunctionDefinition]:
        """Get a tool definition by its name."""
        return _TOOL_BY_NAME.get(name)

    # ------------------------------------------------------------------
    # Public search entry point
    # ------------------------------------------------------------------

    def search_tools(
        self,
        query: str,
        model: Optional[AIModel] = None,
        max_results: int = DEFAULT_SEARCH_RESULTS,
    ) -> List[FunctionDefinition]:
        """Search for tools matching a query description.

        Dispatches to local or API search based on ``TOOL_SEARCH_MODE`` env var.

        Args:
            query: Description of what the user wants to accomplish.
            model: AI model to use for matching (API mode only).
            max_results: Maximum number of tools to return (1 to MAX_SEARCH_RESULTS).

        Returns:
            List of matching tool definitions, ordered by relevance.
        """
        if not query or not query.strip():
            _logger.warning("Tool search called with empty query")
            return []
        self.last_error = None

        # Clamp max_results to valid range
        max_results = max(1, min(MAX_SEARCH_RESULTS, max_results))

        mode = configured_search_mode()

        # Check cache
        cache_key = f"{mode}:{query.lower().strip()}:{max_results}"
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached

        if mode == "api":
            results = self._search_tools_api(query, model, max_results)
        elif mode == "hybrid":
            results = self.search_tools_local(query, max_results)
            if not results or self._last_local_top_score < CONFIDENCE_THRESHOLD:
                results = self._search_tools_api(query, model, max_results)
        else:  # "local" (default)
            results = self.search_tools_local(query, max_results)

        _cache_put(cache_key, results)
        return results

    # ------------------------------------------------------------------
    # Local search
    # ------------------------------------------------------------------

    def search_tools_local(
        self,
        query: str,
        max_results: int = 10,
    ) -> List[FunctionDefinition]:
        """Search for tools using fast local keyword/category matching.

        No API call is made. Scoring uses:
        1. Category keyword boost (+5.0)
        2. Inverted index name match (+3.0)
        3. Inverted index description match (+1.0)
        4. Exact tool name match (+8.0)
        5. Action-verb alignment (+2.0)
        6. Intent boosts for confusion clusters

        Args:
            query: Description of what the user wants to accomplish.
            max_results: Maximum number of tools to return.

        Returns:
            List of matching tool definitions, ordered by score.
        """
        query_tokens = self._fold_destructive_verbs(self._tokenize(query))
        if not query_tokens:
            return []

        scores: Dict[str, float] = defaultdict(float)

        # 1. Exact tool name match
        for token in query_tokens:
            if token in _ALL_TOOL_NAMES:
                scores[token] += 8.0

        # Also check underscore-joined bigrams/trigrams for multi-word tool names
        for i in range(len(query_tokens)):
            for j in range(i + 1, min(i + 4, len(query_tokens) + 1)):
                candidate = "_".join(query_tokens[i:j])
                if candidate in _ALL_TOOL_NAMES:
                    scores[candidate] += 8.0

        # 2. Category keyword boost
        matched_categories: set[str] = set()
        for token in query_tokens:
            cats = _CATEGORY_KEYWORD_INDEX.get(token, [])
            matched_categories.update(cats)

        for cat_name in matched_categories:
            cat_entry = TOOL_CATEGORIES[cat_name]
            for tool_name in cat_entry["tools"]:
                if tool_name in _ALL_TOOL_NAMES:
                    scores[tool_name] += 5.0

        # 3. Inverted index name match
        for token in query_tokens:
            for tool_name in _TOOL_NAME_INDEX.get(token, []):
                scores[tool_name] += 3.0

        # 4. Inverted index description match
        for token in query_tokens:
            for tool_name in _TOOL_DESC_INDEX.get(token, []):
                scores[tool_name] += 1.0

        # 5. Action-verb alignment
        for token in query_tokens:
            prefix = _ACTION_VERB_MAP.get(token)
            if prefix:
                for tool_name in _ALL_TOOL_NAMES:
                    if tool_name.startswith(prefix):
                        scores[tool_name] += 2.0

        # 6. Intent boosts (same as existing _tool_score confusion boosts)
        self._apply_intent_boosts(query_tokens, scores, raw_query=query)

        # 7. Only offer run_tests when the query is about tests
        token_set = set(query_tokens)
        if not token_set & TEST_QUERY_WORDS:
            scores.pop("run_tests", None)

        # Sort by score descending, then alphabetically for ties; destructive tools go
        # after every other match unless the query asks to delete/clear/reset something.
        demote_destructive = not token_set & DESTRUCTIVE_QUERY_WORDS
        ranked = sorted(
            scores.items(),
            key=lambda item: (demote_destructive and item[0].startswith(DESTRUCTIVE_TOOL_PREFIXES), -item[1], item[0]),
        )

        # Return top results as full FunctionDefinition objects
        # Relative to the leading match, so a demoted destructive tool's high score
        # does not cut the matches ranked ahead of it
        min_score = RELATIVE_SCORE_CUTOFF * ranked[0][1] if ranked else 0.0
        results: List[FunctionDefinition] = []
        for tool_name, score in ranked:
            if score <= 0:
                break
            if score < min_score:
                continue  # Demoted destructive tools follow lower scores, so keep scanning
            tool = _TOOL_BY_NAME.get(tool_name)
            if tool is not None:
                results.append(tool)
                if len(results) >= max_results:
                    break

        # Store top score for hybrid-mode confidence check (the demotion only reorders,
        # so the best raw score is the confidence signal)
        self._last_local_top_score = max(scores.values()) if scores else 0.0

        _logger.info(f"Local tool search for '{query}' found {len(results)} tools")
        return results

    @staticmethod
    def _fold_destructive_verbs(tokens: List[str]) -> List[str]:
        """Map inflected destructive verbs to their base form ("deleting" -> "delete")."""
        token_set = set(tokens)
        folded: List[str] = []
        for token in tokens:
            match = _DESTRUCTIVE_INFLECTION_RE.match(token)
            if match is None:
                folded.append(token)
            elif match.group(1):
                folded.append(match.group(1) + "e")
            elif match.group(2):
                folded.append(match.group(2))
            elif token_set & _DROP_CONSTRUCTION_WORDS:
                folded.append(token)
            else:
                folded.append("delete")
        return folded

    @staticmethod
    def _may_be_function_plot(token_set: set[str], raw_lower: str) -> bool:
        """False when the query names a shape, point or chart, unless it defines y or f(x)."""
        named = token_set & _NOT_A_FUNCTION_WORDS
        if not named:
            return True
        return named <= {"point", "points"} and _FUNCTION_DEFINITION_RE.search(raw_lower) is not None

    @staticmethod
    def _describes_graph_structure(token_set: set[str], raw_query: str) -> bool:
        """Whether a query that says "graph" means vertices and edges, not a function plot."""
        raw_lower = raw_query.lower()
        if token_set & _GRAPH_STRUCTURE_WORDS or _GRAPH_FAMILY_RE.search(raw_lower):
            return True
        if token_set & _OTHER_GRAPH_WORDS:
            return False
        if _EDGE_LIST_RE.search(raw_query):  # before the notation check: "->" contains ">"
            return True
        if _FUNCTION_NOTATION_RE.search(raw_lower):
            return False
        if token_set & _GRAPH_VERTEX_WORDS and token_set & _GRAPH_EDGE_WORDS:
            return True
        return _BARE_GRAPH_REQUEST_RE.match(raw_lower) is not None

    @staticmethod
    def _names_graph_theory(token_set: set[str], raw_query: str) -> bool:
        """Whether a query uses graph-theory words (one unambiguous word, or two everyday ones)
        and gives no number lists, which make it a data question."""
        if _NUMBER_LIST_RE.search(raw_query):
            return False
        return bool(token_set & _GRAPH_THEORY_ONLY_WORDS) or len(token_set & _GRAPH_THEORY_AMBIGUOUS_WORDS) >= 2

    @staticmethod
    def _names_polar_curve(token_set: Set[str], raw_lower: str) -> bool:
        """Whether a query is about a polar curve r(θ), not a polar point, grid or conversion.

        "Plot r = 1 + cos(θ)", "the cardioid", "polar curve f_polar", "the rose curve" are;
        "the point with r = 2 and θ = π/3", "convert (r=5, theta=0.9) to cartesian", "switch
        to a polar grid and plot y = sin(x)", "plot (2, π/3) in polar coordinates" and "a
        vector with magnitude r = 5 at θ = 30°" are not.
        """
        if token_set & _POLAR_NOT_CURVE_WORDS:
            return False
        if token_set & {"parametric", "parametrically"} or _PARAMETRIC_RE.search(raw_lower):
            # "a cardioid using x(t) = ..., y(t) = ...": a parametric curve
            return False
        equation = bool(_POLAR_CURVE_RE.search(raw_lower)) and ("θ" in raw_lower or "theta" in token_set)
        if _POLAR_EQUATION_RE.search(raw_lower):
            # "plot r = 2sin(3θ) and measure the angle between two petals": the curve is given
            return True
        if token_set & _POLAR_SHAPE_WORDS:
            return False
        # A named curve is a curve on any grid: "plot a cardioid on a polar grid"
        names_curve = token_set & _POLAR_CURVE_NAMES or "limaçon" in raw_lower
        if names_curve or any(token.endswith("_polar") for token in token_set):
            return True
        if "rose" in token_set and token_set & {"curve", "petal", "petals", "polar"}:
            return True
        if _POLAR_CURVE_PHRASE_RE.search(raw_lower):
            return True
        if token_set & {"grid", "coordinates"} and not equation:
            # The polar grid, or a point in polar coordinates, unless an r(θ) is given
            return False
        if "polar" in token_set and token_set & _POLAR_CURVE_NOUNS:
            return True
        return equation

    @staticmethod
    def _asks_for_curve_length(token_set: Set[str], raw_query: str, raw_lower: str) -> bool:
        """Whether a query asks for the length of a curve: "arc length of y = x^2", "the length of
        the spiral", "distance travelled by (t^2, t^3)"; not "the length of segment AB", nor a
        loop, arc or path of a graph of vertices and edges ("the length of the loop in graph G")."""
        if (
            token_set & (_GRAPH_STRUCTURE_WORDS | _GRAPH_THEORY_ONLY_WORDS) or _NAMED_GRAPH_RE.search(raw_query)
        ) and not (_FUNCTION_DEFINITION_RE.search(raw_lower) or _POLAR_CURVE_RE.search(raw_lower)):
            return False
        if _CURVE_LENGTH_RE.search(raw_lower) or _CURVE_PART_LENGTH_RE.search(raw_lower):
            return True
        if (
            _ITS_LENGTH_RE.search(raw_lower)
            and _NAMES_CURVE_RE.search(raw_lower)
            and not _ITS_OTHER_SHAPE_RE.search(raw_lower)
        ):
            return True
        return bool(
            _DISTANCE_TRAVELLED_RE.search(raw_lower)
            and _PLANE_MOTION_RE.search(raw_lower)
            and not _NOT_PATH_DISTANCE_RE.search(raw_lower)
            and not _BETWEEN_POINTS_RE.search(raw_query)
        )

    @staticmethod
    def _asks_for_histogram(token_set: set[str]) -> bool:
        """Whether a query asks for a histogram of data, not a bar chart of grouped values
        ("a histogram-like bar plot from these grouped values" is a bar chart)."""
        if not token_set & _HISTOGRAM_WORDS:
            return False
        return not (token_set & {"bar", "bars"} and token_set & {"grouped", "like", "categories", "category"})

    @staticmethod
    def _asks_for_custom_fit(token_set: Set[str], raw_lower: str) -> bool:
        """A fit of a model to data asked for without "fit" or "regression" (see _FIT_PHRASE_RE)."""
        if _FIT_PHRASE_RE.search(raw_lower) and not _LEAST_SQUARES_ALGEBRA_RE.search(raw_lower):
            return True
        return bool(
            token_set & _DATA_WORDS and token_set & _DATA_MODEL_WORDS and _FUNCTION_DEFINITION_RE.search(raw_lower)
        )

    @staticmethod
    def _asks_for_box_plot(token_set: set[str]) -> bool:
        """Whether a query asks for a box plot: "boxplot", whiskers, or "box" with plot or chart
        and no function words (a bare "box" is a rectangle)."""
        if token_set & _BOX_PLOT_WORDS:
            return True
        if "box" not in token_set or not token_set & {"plot", "plots", "chart", "diagram"}:
            return False
        # "plot the function inside the box": a function plot, not a box plot
        return not token_set & {"function", "functions", "curve", "graph", "equation"}

    @staticmethod
    def _penalize(scores: Dict[str, float], tools: Tuple[str, ...], amount: float) -> None:
        """Lower the tools' scores, dropping any that reach 0 (ranking stops at the first score <= 0)."""
        for tool in tools:
            if tool not in scores:
                continue
            scores[tool] -= amount
            if scores[tool] <= 0:
                del scores[tool]

    @staticmethod
    def _boost_sequence_tools(token_set: Set[str], raw_lower: str, scores: Dict[str, float]) -> None:
        """plot_cobweb for an iteration's orbit, plot_sequence for the terms of a sequence.

        Sums, series, limits and convergence tests of sequences stay with evaluate_expression,
        simplify and limit (both tools are lowered, which also cancels the name match of
        "sequence"); sequences of actions, transformations, graph traversals or objects are not
        number sequences; deleting, zooming to or saving a plot is left to those tools.
        """
        if token_set & _SEQUENCE_REQUEST_EXCLUDED_WORDS:
            if token_set & DESTRUCTIVE_QUERY_WORDS:
                # "remove the cobweb diagram", "delete the sequence": delete_plot, not a new plot
                ToolSearchService._penalize(scores, ("plot_sequence", "plot_cobweb"), 6.0)
                named = token_set & (_SEQUENCE_WORDS | _COBWEB_WORDS)
                if named and not token_set & (_NOT_NUMBER_SEQUENCE_WORDS - {"named"}):
                    scores["delete_plot"] += 8.0
            return
        partial_sums = "partial sum" in raw_lower
        time_series = "time series" in raw_lower
        sum_words = token_set & _SEQUENCE_SUM_WORDS and not partial_sums and not time_series
        cobweb_words = token_set & _COBWEB_WORDS
        if cobweb_words == {"staircase"} and token_set & {"function", "floor", "ceil", "ceiling", "step"}:
            cobweb_words = set()  # the staircase (floor) function
        web = bool(cobweb_words) or ("web" in token_set and bool(token_set & _PLOT_NOUN_WORDS))
        if sum_words and not web:
            ToolSearchService._penalize(scores, ("plot_sequence", "plot_cobweb"), 8.0)
            return
        fixed_point = "fixed point" in raw_lower.replace("-", " ")
        iterates = bool(token_set & _ITERATION_WORDS) or "logistic map" in raw_lower
        if iterates and not fixed_point:
            names_map = _ITERATION_MAP_RE.search(raw_lower) is not None
            roots = token_set & _ROOT_WORDS
            if roots == {"zero"} and _ZERO_START_RE.search(raw_lower):
                roots = set()  # "iterate x^2 - 1 starting from zero": a start, not a root
            if token_set & _ROOT_METHOD_WORDS or (roots and not names_map):
                iterates = False
        stability = fixed_point and bool(token_set & _STABILITY_WORDS)
        next_term = _NEXT_TERM_RE.search(raw_lower) is not None
        # "the orbit x(t) = 2cos(t), y(t) = sin(t)" is a curve; x(t+1) = 3.2 x(t)(1 - x(t)) is not
        parametric = "(t)" in raw_lower.replace(" ", "") and not _DISCRETE_TIME_RE.search(raw_lower)
        if (web or next_term or stability or iterates) and not (token_set & _NOT_ITERATION_WORDS or parametric):
            # A named web or cobweb outranks the curve words it is drawn with ("a web plot for the logistic map")
            scores["plot_cobweb"] += 12.0 if web else 10.0
            return
        terms_named = bool(
            token_set & _SEQUENCE_WORDS
            or _SEQUENCE_TERM_RE.search(raw_lower)
            or _FIRST_TERMS_RE.search(raw_lower)
            or partial_sums
        )
        plotted = bool(token_set & _SEQUENCE_PLOT_VERBS) and terms_named
        if (token_set & _SEQUENCE_LIMIT_WORDS or _ORDINAL_TERM_RE.search(raw_lower)) and not plotted:
            ToolSearchService._penalize(scores, ("plot_sequence", "plot_cobweb"), 8.0)
            return
        not_numbers = token_set & _NOT_NUMBER_SEQUENCE_WORDS
        if not_numbers == {"steps"} and _COUNTED_STEPS_RE.search(raw_lower):
            not_numbers = set()
        if not_numbers:
            ToolSearchService._penalize(scores, ("plot_sequence",), 3.0)
            return
        if _PREVIOUS_TERM_RE.search(raw_lower):
            # u(n-1) only appears in a recursion; it outranks the "u(n) =" read as a function
            scores["plot_sequence"] += 14.0
        elif terms_named:
            scores["plot_sequence"] += 10.0

    @staticmethod
    def _boost_distribution_tools(
        token_set: set[str], scores: Dict[str, float], normal_line: bool, compute: bool = True
    ) -> None:
        """compute_distribution for probabilities and quantiles, plot_distribution for pictures.

        A distribution is named outright (binomial, poisson, chi, student, calculator names
        such as normalcdf), or by an everyday word (normal, exponential, uniform, geometric)
        next to a distribution word; exponential growth, geometric sequences and uniform
        scaling stay with their own tools. ``compute=False`` keeps only the picture boost.
        """
        named = bool(token_set & _DISTRIBUTION_NAME_WORDS) or bool(
            token_set & _AMBIGUOUS_DISTRIBUTION_WORDS and token_set & _DISTRIBUTION_CONTEXT_WORDS
        )
        if "normal" in token_set and not normal_line:
            named = True
        asks_probability = bool(token_set & _PROBABILITY_WORDS)
        # "critical value of the t distribution": the one-letter name is lost, its context is not.
        named = named or (asks_probability and bool(token_set & _DISTRIBUTION_CONTEXT_WORDS - _PROBABILITY_WORDS))
        if not (named or asks_probability):
            return
        if token_set & _PICTURE_WORDS:
            if named:
                scores["plot_distribution"] += 6.0
            return
        if not compute:
            return
        # Calculator names (invNorm, binomcdf) outrank evaluate_expression's call-syntax boost.
        scores["compute_distribution"] += (10.0 if token_set & _DISTRIBUTION_NAME_WORDS else 8.0) if named else 3.0

    @staticmethod
    def _inference_intent(raw_lower: str) -> set[str]:
        """The inference tools a query asks for; compute_distribution for a known statistic's tail.

        "p-value for t = 2.1 with 15 df" names a statistic's value and "critical value of t with
        5 df" or "z* for 90% confidence" a quantile: distribution questions. χ² tests ask for
        chi_squared_test (checked first: "chi-square test" also reads as a test), t/z tests,
        p-values and hypotheses for hypothesis_test, and confidence intervals or margins of
        error for confidence_interval.
        """
        function = _FUNCTION_CONTEXT_RE.search(_DATA_VALUES_RE.sub(" ", raw_lower))
        if _STATISTIC_P_VALUE_RE.search(raw_lower) and not (_NUMBER_LIST_RE.search(raw_lower) or function):
            if _STATISTIC_VALUE_RE.search(raw_lower):
                return {"compute_distribution"}
        if (
            _NAMED_DISTRIBUTION_RE.search(raw_lower)
            and _INFERENCE_SIGNAL_RE.search(raw_lower)
            and not (function or _CHI_SQUARED_TEST_RE.search(raw_lower) or _Z_TEST_RE.search(raw_lower))
            and not set(re.findall(r"[a-z]+", raw_lower)) & _SAMPLE_SUMMARY_WORDS
        ):
            return {"compute_distribution"}
        tools: set[str] = set()
        if _CRITICAL_VALUE_RE.search(raw_lower) and _CRITICAL_CONTEXT_RE.search(raw_lower) and not function:
            tools.add("compute_distribution")
        if _CHI_SQUARED_TEST_RE.search(raw_lower):
            tools.add("chi_squared_test")
        elif _HYPOTHESIS_TEST_RE.search(raw_lower) and "theorem" not in raw_lower:
            # "the critical value of t at the 5% level" names a level, not a test; "the second derivative
            # test on f(x) = x^2 - alpha x with alpha = 0.3" is calculus.
            if (not tools or _TEST_WORD_RE.search(raw_lower)) and not (
                function and not _STATISTICS_CONTEXT_RE.search(raw_lower)
            ):
                tools.add("hypothesis_test")
        if _CONFIDENCE_INTERVAL_RE.search(raw_lower) and not (function or _PARAMETRIC_RE.search(raw_lower)):
            tools.add("confidence_interval")
        elif _CONFIDENCE_INTERVAL_RE.search(raw_lower) and _STATISTICS_CONTEXT_RE.search(raw_lower):
            # "draw x(t) = t^2, y(t) = t^3 over the t-interval (-1, 1)" is a parameter range.
            tools.add("confidence_interval")
        return tools

    @staticmethod
    def _boost_inference_tools(tools: set[str], token_set: set[str], scores: Dict[str, float]) -> None:
        """Raise the tools ``_inference_intent`` found above the statistics and test-word matches.

        A picture of a distribution ("plot a normal and shade the p-value") gets no boost and
        ranks below plot_distribution, which draws it; "show the p-value of a t test" is not one. A critical value asked next to a test ranks behind the test, and a confidence
        interval of a regression slope or correlation stays with fit_regression.
        """
        drawing = scores.get("plot_distribution", 0.0)
        draws_distribution = token_set & _PICTURE_WORDS and token_set & (
            _DISTRIBUTION_PICTURE_WORDS | _DISTRIBUTION_NAME_WORDS
        )
        if draws_distribution and drawing > 0.0:
            for tool in tools:
                if scores.get(tool, 0.0) >= drawing:
                    scores[tool] = drawing - 0.5
            return
        for tool in tools:
            if tool in ("confidence_interval", "hypothesis_test") and token_set & _REGRESSION_WORDS:
                scores.pop(tool, None)
                continue
            boost = 14.0
            if tool == "compute_distribution" and tools & {"hypothesis_test", "chi_squared_test"}:
                boost = 10.0  # a test's critical value: the test first
            if tool == "confidence_interval" and "compute_distribution" in tools:
                boost = 4.0  # "critical z value for 95% confidence": the quantile first
            scores[tool] += boost

    @staticmethod
    def _quiet_inference_tools(token_set: set[str], scores: Dict[str, float]) -> None:
        """No inference intent: the tool names' "test" and "interval" do not make a ratio test,
        a symmetry test or an interval of x a statistics request."""
        if token_set & TEST_QUERY_WORDS and not token_set & _SAMPLE_WORDS:
            scores.pop("hypothesis_test", None)
            scores.pop("chi_squared_test", None)
            # Their descriptions name hypothesis_test, which indexes as "test".
            for tool in ("compute_distribution", "confidence_interval"):
                if tool in scores:
                    scores[tool] -= 1.0
        if token_set & {"interval", "intervals"}:
            scores.pop("confidence_interval", None)

    @staticmethod
    def _boost_implicit_tools(token_set: set[str], scores: Dict[str, float], raw_lower: str) -> None:
        """Implicit curves and inequality regions: drawing them, and editing them by name.

        A relation in x and y (implicit_intent) puts draw_implicit_curve or shade_inequality
        first; "delete the implicit curve c1" and "make implicit curve c1 blue" go to its delete
        and update tools; deleting or recolouring a shaded region or area goes to the colored
        area tools, which edit shaded inequality regions too.
        """
        if "implicit" in token_set and token_set & {"differentiation", "differentiate", "derivative", "dy"}:
            # Implicit differentiation: derivatives of F(x, y), not a curve to draw
            scores["derive"] += 8.0
            for name in ("draw_implicit_curve", "update_implicit_curve", "delete_implicit_curve"):
                scores.pop(name, None)
            return
        deleting = bool(token_set & {"delete", "remove", "erase"})
        editing = bool(token_set & (_POLAR_UPDATE_VERBS | _POLAR_EDIT_WORDS | {"opacity", "transparency"}))
        if "implicit" in token_set and token_set & {"curve", "curves", "plot", "graph"}:
            if deleting:
                scores["delete_implicit_curve"] += 12.0
                return
            if editing and not token_set & _GRAPH_VERBS:
                scores["update_implicit_curve"] += 12.0
                return
            if token_set & _GRAPH_VERBS and not token_set & (_IMPLICIT_EXCLUDED_WORDS | _IMPLICIT_MEASURE_WORDS):
                scores["draw_implicit_curve"] += 8.0
        intent = implicit_intent(raw_lower)
        if intent is None and _explicit_function(raw_lower):
            # "draw y = a*sin(b*x)": the implicit tool's words must not put it above the
            # function tool
            drawn_score = scores.get("draw_implicit_curve", 0.0)
            if drawn_score >= max(scores.values(), default=0.0) and drawn_score > 0:
                scores["draw_function"] = max(scores["draw_function"], drawn_score + 0.5)
        if intent is not None and deleting:
            scores["delete_implicit_curve" if intent == "curve" else "delete_colored_area"] += 12.0
            return
        if intent is not None:
            drawn = "shade_inequality" if intent == "region" else "draw_implicit_curve"
            leading = max(scores.values(), default=0.0)
            named_shape = intent == "curve" and "implicit" not in token_set and token_set & {"circle", "ellipse"}
            if named_shape:
                # "graph the circle x^2 + y^2 = 4": the circle tool stays first, the implicit
                # curve second
                shape_tool = "create_circle" if "circle" in token_set else "create_ellipse"
                scores[shape_tool] = max(scores[shape_tool], leading) + 1.0
                scores[drawn] = max(scores[drawn], leading)
                return
            if implicit_measuring(raw_lower):
                # "plot x^2 + y^2 = 4 and find its perimeter": a measuring tool that leads stays
                # first; the drawing tools that cannot draw the relation go below it
                unable = (
                    "draw_function",
                    "draw_piecewise_function",
                    "create_colored_area",
                    "create_region_colored_area",
                )
                scores[drawn] = max(scores[drawn], leading - 0.01)
                for name in unable:
                    if name in scores and scores[name] >= scores[drawn]:
                        scores[name] = scores[drawn] - 0.005
                return
            scores[drawn] = max(scores[drawn], leading) + 6.0
            if intent == "curve" and _explicit_function(raw_lower):
                # "draw y = x^2 and x^2 + y^2 = 4": the function tool too
                scores["draw_function"] = max(scores["draw_function"], scores[drawn] - 0.01)
            return
        region_words = token_set & {"region", "shaded", "shading", "feasible"}
        if "area" in token_set and re.search(
            r"\b(?:colou?red|shaded|filled)\s+areas?\b|\bareas?\s+[a-z]\w*\d", raw_lower
        ):
            region_words = region_words | {"area"}  # "the colored area", "area A1"; not "its area is 10"
        tool: Optional[str] = None
        creating = token_set & {"create", "draw", "plot", "graph", "sketch", "between", "under", "fill", "shade"}
        # "fill the region inside circle c1", "the region enclosed by AB, BC": a new area
        creating = creating or token_set & {"inside", "enclosed", "bounded", "outside", "within"}
        named = re.search(r"\b(?:region|area)\s+[a-z]\w*\d", raw_lower)
        if named and not token_set & {"between", "under", "inside", "enclosed", "bounded", "outside", "within"}:
            creating = set()  # "shade region R2 blue", "fill region R1 with yellow": an existing area
        # "delete point P in the shaded region": another object goes
        other_object = re.search(
            r"\b(?:delete|remove|erase)\s+(?:the\s+)?(?:point|segment|vector|triangle|circle|ellipse|polygon"
            r"|rectangle|function|graph|label|angle|line|curve)s?\b",
            raw_lower,
        )
        if region_words and not creating and not other_object:
            if deleting:
                tool = "delete_colored_area"
            elif token_set & (_POLAR_UPDATE_VERBS | {"set", "opacity", "transparency"}) or (
                editing and re.search(r"\b[a-z]\w*\d+\b", raw_lower)
            ):
                # "change the opacity of the shaded region", "make the region R1 red"; not "color
                # the region enclosed by AB, BC" (a new area)
                tool = "update_colored_area"
        if tool is not None:
            # "delete the shaded region R1", "make the region R1 red": an existing area, so above
            # the create tools that "region" and "shaded" boost
            leading = max(scores.values(), default=0.0)
            scores[tool] = max(scores[tool], leading) + 2.0

    @staticmethod
    def _boost_parameter_tools(token_set: Set[str], raw_query: str, scores: Dict[str, float]) -> None:
        """Sliders: creating, setting, animating, stopping and deleting parameters.

        "parameter" alone also names a distribution's, a fit's or a parametric curve's numbers:
        there it counts for nothing, and the parameter tools lose the points their names and
        descriptions earned. "slider" and "animate" always count, "sweep" except next to arcs and
        angles. Assignments and ranges match the query as written, since a parameter is a
        lowercase name (A is a point).
        """
        raw_lower = raw_query.lower()
        sliders = bool(token_set & _SLIDER_WORDS)
        other_sense = (
            bool(token_set & _OTHER_PARAMETER_CONTEXT)
            or bool(_PARAMETRIC_RE.search(raw_lower))
            or bool(_CURVE_PARAMETER_RE.search(raw_lower))
        )
        parameters = bool(token_set & _PARAMETER_WORDS) and not other_sense
        sweep = bool(token_set & _SWEEP_WORDS) and not token_set & _SWEEP_OTHER_CONTEXT
        animation = (
            bool(token_set & _ANIMATION_WORDS)
            or sweep
            or bool(_PLAY_RE.match(raw_query))
            or bool(_BOUNCE_RE.search(raw_lower))
        )
        ranged = bool(_PARAMETER_RANGE_RE.search(raw_query)) and not token_set & _RANGE_OTHER_CONTEXT
        assignment = bool(
            _PARAMETER_ASSIGNMENT_RE.match(raw_query)
            or _PARAMETER_SETTING_RE.match(raw_query)
            or _BARE_ASSIGNMENT_RE.match(raw_query)
        )
        deletion = bool(_PARAMETER_DELETE_RE.match(raw_query))
        if not (sliders or parameters or animation or ranged or assignment or deletion):
            if other_sense:
                for tool in _PARAMETER_TOOLS:
                    scores.pop(tool, None)
            return
        if animation or ranged:
            scores["animate_parameter"] += 10.0
            scores["set_parameter"] += 4.0
        elif sliders and _STOP_ANIMATION_RE.search(raw_lower):
            scores["animate_parameter"] += 10.0
        if sliders or parameters or assignment:
            # Above the create_* tools that "create" lifts: "create parameters a and b"
            scores["set_parameter"] += 12.0 if parameters and not sliders else 9.0
        if ((sliders or parameters) and token_set & _DELETE_WORDS) or deletion:
            scores["delete_parameter"] += 12.0

    @staticmethod
    def _apply_intent_boosts(
        query_tokens: List[str],
        scores: Dict[str, float],
        raw_query: str = "",
    ) -> None:
        """Apply intent-based score boosts for known confusion clusters."""
        token_set = set(query_tokens)
        raw_lower = raw_query.lower() if raw_query else " ".join(query_tokens)

        # -- Transforms --
        if token_set & {"move", "shift", "translate", "slide"}:
            scores["translate_object"] += 6.0
        if token_set & {"turn", "spin", "rotate"}:
            scores["rotate_object"] += 6.0
        if token_set & {"reflect", "mirror", "flip"}:
            scores["reflect_object"] += 4.0
        if token_set & {"twice", "double", "bigger", "larger", "smaller", "big"}:
            scores["scale_object"] += 8.0

        # -- Areas / shading --
        if token_set & {"shade", "shading", "color", "fill", "highlight"}:
            scores["create_colored_area"] += 5.0
            scores["create_region_colored_area"] += 4.0
        if token_set & {"area"}:
            scores["calculate_area"] += 2.0
            scores["create_colored_area"] += 3.0
            scores["create_region_colored_area"] += 2.0
        if token_set & {"region", "between"}:
            scores["create_region_colored_area"] += 5.0
            scores["create_colored_area"] += 3.0

        # -- Statistics --
        # "the normal to f at x=2", "tangent and normal", "normal to y=x^2": a normal line, unless
        # distribution words say otherwise.
        normal_line = "normal" in token_set and bool(
            token_set & {"line", "perpendicular"}
            or (
                not token_set & _DISTRIBUTION_CONTEXT_WORDS
                and (
                    _FUNCTION_DEFINITION_RE.search(raw_lower)
                    or _NORMAL_LINE_RE.search(raw_lower)
                    or "tangent" in token_set
                )
            )
        )
        if token_set & {"distribution", "gaussian", "bell"}:
            scores["plot_distribution"] += 6.0
        if token_set & {"normal", "normally"} and not normal_line:
            scores["plot_distribution"] += 4.0
        inference = ToolSearchService._inference_intent(raw_lower)
        tests_data = bool(inference - {"compute_distribution"})
        # A test's p-value or interval is not a distribution question; its picture still is.
        ToolSearchService._boost_distribution_tools(token_set, scores, normal_line, compute=not inference)
        if inference:
            ToolSearchService._boost_inference_tools(inference, token_set, scores)
            if not token_set & _TEST_SUITE_WORDS:
                scores.pop("run_tests", None)
        else:
            ToolSearchService._quiet_inference_tools(token_set, scores)
        if _SAMPLE_SIZE_RE.search(raw_lower):
            # Planning n for a margin of error is arithmetic the inference tools cannot do.
            scores.pop("confidence_interval", None)
            scores.pop("hypothesis_test", None)
        ToolSearchService._boost_sequence_tools(token_set, raw_lower, scores)
        histogram = ToolSearchService._asks_for_histogram(token_set)
        box_plot = ToolSearchService._asks_for_box_plot(token_set)
        if token_set & {"bar", "bars"}:
            scores["plot_bars"] += 6.0
        if histogram:
            # "a bar chart of the bin counts": the bar chart that was named wins
            scores["plot_histogram"] += 3.0 if token_set & {"bar", "bars"} else 8.0
        if box_plot:
            scores["plot_box"] += 10.0
        # A scatter plot asked for its fit or trend line is a regression ("best-fit line for this scatter data")
        if token_set & _SCATTER_WORDS and not token_set & _FIT_WORDS:
            scores["plot_scatter"] += 8.0
        # "plot y = 2x + 1 on the scatter plot": the function is drawn over the data
        if token_set & _SCATTER_WORDS and (_FUNCTION_EQUATION_RE.search(raw_lower) or token_set & _FUNCTION_NAME_WORDS):
            scores["draw_function"] += 4.0
        if token_set & {"regression", "fit", "fitting", "trend"} or ToolSearchService._asks_for_custom_fit(
            token_set, raw_lower
        ):
            scores["fit_regression"] += 6.0
        # A test or interval of a mean is not a summary of the data.
        if token_set & _DESCRIPTIVE_STATISTICS_WORDS and not tests_data:
            scores["compute_descriptive_statistics"] += 7.0
        if {"five", "summary"} <= token_set and not box_plot:
            # "the five-number summary of 4, 8, 15": statistics, not an expression to evaluate
            scores["compute_descriptive_statistics"] += 8.0
        # A fit that is asked for its correlation belongs to fit_regression, whose linear fit reports r;
        # a covariance matrix is linear algebra, and correlating vertices, edges or paths is a graph
        # analysis. A lone "graph" or "tree" is a plot or data ("graph the correlation of x and y",
        # "correlation between tree age and height").
        if token_set & {"correlation", "correlate", "correlated", "covariance", "pearson"} and not (
            token_set & {"fit", "fitting", "regression", "matrix", "matrices"}
            or ToolSearchService._names_graph_theory(token_set, raw_lower)
        ):
            scores["compute_descriptive_statistics"] += 6.0

        # -- Linear algebra --
        if token_set & {"determinant", "eigenvalue", "matrix", "matrices"}:
            scores["evaluate_linear_algebra_expression"] += 6.0
        if "multiply" in token_set and token_set & {"matrix", "matrices"}:
            scores["evaluate_linear_algebra_expression"] += 6.0

        # -- Undo/redo --
        if "undo" in token_set:
            scores["undo"] += 8.0
        if "redo" in token_set:
            scores["redo"] += 8.0
        if token_set & {"oops", "revert"}:
            scores["undo"] += 8.0
        if "back" in token_set and "go" in token_set:
            scores["undo"] += 8.0

        # -- Tangent/normal lines --
        if "tangent" in token_set:
            scores["draw_tangent_line"] += 6.0
        if normal_line:
            scores["draw_normal_line"] += 6.0

        # -- Roots, extrema and intersections of plotted functions --
        _curve_words = {"function", "functions", "curve", "curves", "graph", "graphs", "plotted", "plot", "local"}
        if token_set & {"extrema", "extremum", "maxima", "minima", "turning"}:
            scores["find_function_features"] += 8.0
        if token_set & {"inflection", "inflections", "concavity", "concave", "convex"}:
            scores["find_function_features"] += 10.0
        if token_set & {"maximum", "minimum", "maximums", "minimums"} and not (
            token_set & {"spanning", "tree", "path", "weight", "weighted", "flow"}
        ):
            scores["find_function_features"] += 12.0 if "local" in token_set else 8.0
        _shape_words = {
            "segment",
            "segments",
            "line",
            "lines",
            "circle",
            "circles",
            "ellipse",
            "polygon",
            "vector",
            "polygons",
            "triangle",
            "triangles",
            "rectangle",
            "rectangles",
            "square",
            "quadrilateral",
            "pentagon",
            "hexagon",
        }
        if token_set & {"intersect", "intersection", "intersections", "intersects", "meet", "cross"} and (
            token_set & _curve_words or not token_set & _shape_words
        ):
            scores["find_function_features"] += 8.0
        _on_canvas_words = {"plotted", "curve", "graph", "place", "mark"}
        if token_set & {"roots", "root", "zeros", "zero"} and token_set & _on_canvas_words:
            scores["find_function_features"] += 8.0

        # -- Intersections of segments, circles, ellipses and curves --
        _meet_words = {"intersect", "intersection", "intersections", "intersects", "meet", "meets", "cross", "crosses"}
        _object_words = _shape_words | {"vectors", "ellipses", "arc", "arcs", "parametric"}
        if token_set & _meet_words:
            scores["find_intersections"] += 12.0 if token_set & _object_words else 3.0

        # -- Constructions --
        if "inscribed" in token_set and token_set & {"circle"}:
            scores["construct_incircle"] += 10.0
        if "circumscribed" in token_set and token_set & {"circle"}:
            scores["construct_circumcircle"] += 10.0
        if token_set & {"perpendicular"}:
            # Question form ("are X and Y perpendicular?") → inspect, not construct
            is_question = (
                raw_lower.endswith("?")
                or "each other" in raw_lower
                or raw_lower.lstrip().startswith("are ")
                or raw_lower.lstrip().startswith("is ")
                or token_set & {"check", "verify", "whether"}
            )
            if is_question:
                scores["inspect_relation"] += 10.0
            else:
                scores["construct_perpendicular_bisector"] += 3.0
                scores["construct_perpendicular_from_point"] += 3.0
        if token_set & {"midpoint", "middle"}:
            scores["construct_midpoint"] += 6.0

        # -- Delete with casual language --
        if "rid" in token_set:
            # "get rid of" is a common idiom for delete
            for tool_name in _ALL_TOOL_NAMES:
                if tool_name.startswith("delete_"):
                    scores[tool_name] += 4.0
                # Penalize create_ tools when intent is clearly delete
                if tool_name.startswith("create_"):
                    scores[tool_name] -= 6.0

        # -- Solve family --
        # "Solve x^2 - 5x + 6 < 0", "for which x is |x - 1| >= 2?": the solution set of an
        # inequality, which solve gives. Shading or plotting one is left to the drawing tools,
        # an area, integral, derivative, extremum, ... over a range to their own tools, and a
        # function defined by cases ("f(x) = x for x < 0 and x^2 when x >= 0") to
        # draw_piecewise_function.
        condition_rule = _PIECEWISE_RE.search(raw_lower) is not None
        defines_function = bool(_FUNCTION_DEFINITION_RE.search(raw_lower) or token_set & _DEFINES_FUNCTION_WORDS)
        solves_inequality = (
            bool(_INEQUALITY_SIGN_RE.search(raw_lower) or token_set & {"inequality", "inequalities"})
            and bool(token_set & _INEQUALITY_SOLVE_WORDS)
            and not token_set & _INEQUALITY_OTHER_WORDS
            and not _PROBABILITY_CALL_RE.search(raw_lower)
            and not _NAMES_RELATION_RE.search(raw_query)
            and not (condition_rule and (defines_function or token_set & _VALUE_QUESTION_WORDS))
        )
        if solves_inequality:
            scores["solve"] += 6.0
        if token_set & {"solve", "find"} and token_set & {"system", "simultaneous", "equations"}:
            scores["solve_system_of_equations"] += 8.0
        elif token_set & {"system", "simultaneous"}:
            scores["solve_system_of_equations"] += 6.0
        # Detect multiple equations: "... and ..." pattern with = signs
        _eq_count = raw_lower.count("=")
        if _eq_count >= 2 and token_set & {"solve", "find"}:
            scores["solve_system_of_equations"] += 6.0
        elif _eq_count >= 2 and " and " in raw_lower:
            scores["solve_system_of_equations"] += 5.0
        if token_set & {"solve", "find"} and token_set & {"numeric", "numerical", "numerically", "approximate", "root"}:
            scores["solve_numeric"] += 6.0
        elif token_set & {"numeric", "numerical", "numerically", "approximate"}:
            scores["solve_numeric"] += 4.0
        if token_set & {"solve"}:
            scores["solve"] += 4.0
        if token_set & {"roots"}:
            scores["solve"] += 6.0
        # Word-problem patterns (cost, spent, buy, how many)
        if token_set & {"cost", "spent", "buy", "price", "total"} and token_set & {"how", "many", "each"}:
            scores["solve_system_of_equations"] += 8.0
            scores["solve"] += 6.0
        elif "how" in token_set and "many" in token_set:
            scores["solve"] += 4.0
            scores["solve_system_of_equations"] += 3.0
        # "find x" without system/numeric context -> solve
        if "find" in token_set and not (
            token_set
            & {
                "system",
                "simultaneous",
                "numeric",
                "numerical",
                "numerically",
                "approximate",
                "shortest",
                "path",
                "bfs",
                "dfs",
            }
        ):
            scores["solve"] += 3.0

        # -- Calculus --
        if token_set & {"derivative", "differentiate", "diff"} or _D_BY_D_RE.search(raw_lower) is not None:
            scores["derive"] += 6.0
        if token_set & {"integral", "integrate", "integration"}:
            scores["integrate"] += 6.0
            scores["numeric_integrate"] += 2.0
        if token_set & {"simplify", "reduce"}:
            scores["simplify"] += 6.0
        # An exact fraction or radical comes from simplify (evaluate_expression gives decimals).
        # A function's value at a point or an area ("f(3) as a fraction", "the exact area of
        # the triangle") keeps its own tools first, with simplify behind them.
        wants_exact = bool(token_set & {"exact", "fraction", "fractions", "radical"})
        named_at_point = wants_exact and _NAMED_FUNCTION_AT_POINT_RE.search(raw_lower) is not None
        at_point = named_at_point or _FUNCTION_AT_POINT_RE.search(raw_lower) is not None
        curve_length = ToolSearchService._asks_for_curve_length(token_set, raw_query, raw_lower)
        exact_alongside = wants_exact and (named_at_point or curve_length or bool(token_set & _MEASUREMENT_WORDS))
        if curve_length:
            # arc_length measures it; integrate gives the exact integral of the speed
            scores["arc_length"] += 20.0
            scores["integrate"] += 12.0 if wants_exact else 1.0
            if token_set & {"integral", "integrate", "integration", "numerical", "numerically"}:
                # "use numerical integration to approximate the arc length of y = ...": the integral asked for
                scores["integrate"] += 10.0
                scores["numeric_integrate"] += 12.0
            if (
                token_set & {"draw", "plot", "graph", "sketch"}
                and _FUNCTION_DEFINITION_RE.search(raw_lower)
                and not _PARAMETRIC_RE.search(raw_lower)
            ):
                # "draw y = x^2 and find its arc length": the curve is drawn first
                scores["draw_function"] += 10.0
        elif token_set & _LENGTH_WORDS:
            # Its name and description share these words with every other length
            scores["arc_length"] -= 6.0
        elif _DISTANCE_TRAVELLED_RE.search(raw_lower) and (
            token_set & _LINE_MOTION_WORDS
            or _LINE_MOTION_RE.search(raw_lower)
            or _VELOCITY_COMPONENTS_RE.search(raw_lower)
        ):
            # "the distance travelled with velocity v(t) = 3t^2 from 0 to 2", or from a position x(t),
            # along a line; or from velocity components, the integral of the speed
            scores["integrate"] += 6.0
            scores["numeric_integrate"] += 4.0
            if _VELOCITY_COMPONENTS_RE.search(raw_lower) and "arc_length" in scores:
                # Its description names dx/dt only to send them here
                scores["arc_length"] -= 4.0
        if not curve_length and "arc_length" in scores:
            # Behind the math tools it ties with on category and description words alone
            scores["arc_length"] -= 1.5
        if scores.get("arc_length", 1.0) <= 0.0:
            # A negative score would end the results before the demoted destructive tools
            del scores["arc_length"]
        if wants_exact:
            scores["simplify"] += 3.0 if exact_alongside else 6.0
        only_exact = wants_exact and not exact_alongside
        if token_set & {"mod", "modulo", "remainder"}:
            scores["evaluate_expression"] += 6.0
        if token_set & {"expand", "multiply"} and not (token_set & {"matrix", "matrices"}):
            scores["expand"] += 6.0
        if token_set & {"factor", "factorize", "factorise", "factored"}:
            scores["factor"] += 6.0
        # Partial fractions come from expand(expr, x), as on calculators; "fractions" alone
        # still means an exact answer from simplify
        if (
            token_set & {"fraction", "fractions"} and token_set & _PARTIAL_FRACTION_WORDS
        ) or _SIMPLER_FRACTIONS_RE.search(raw_lower) is not None:
            scores["expand"] += 10.0
            scores["simplify"] -= 6.0
        # Taylor and Maclaurin polynomials; a series to test for convergence is not one
        if token_set & _TAYLOR_WORDS or (
            _TAYLOR_PHRASE_RE.search(raw_lower) is not None and not token_set & _CONVERGENCE_WORDS
        ):
            scores["taylor_polynomial"] += 10.0
            scores["expand"] -= 20.0  # "Taylor expand ln(1+x) at 0", "expand e^x in a power series"
        sum_named = bool(token_set & _SUM_WORDS) or "∑" in raw_lower or "sigma notation" in raw_lower
        if (
            sum_named
            and (_SUM_PHRASE_RE.search(raw_lower) is not None or token_set & _CONVERGENCE_WORDS or "∞" in raw_lower)
            and not token_set & (_NOT_SUM_WORDS | _NOT_STEP_WORDS)  # "a series of circles"
        ):
            scores["simplify"] += 8.0
        if token_set & {"limit", "lim"}:
            scores["limit"] += 6.0
        if token_set & {"compute", "calculate", "evaluate"} and not (
            token_set & {"area", "statistics", "descriptive", "stats", "mean", "median"}
        ):
            scores["evaluate_expression"] += 3.0
        # Values of a function at points: "f(3)", "value of f at 2", "table of values"; not an
        # exact value ("the exact value of sqrt(12)"), which simplify gives
        # "u(1) = 1" in "the recurrence u(n) = n*u(n-1), u(1) = 1" is a first term, not a value to find
        if not only_exact and at_point and not (token_set & _SEQUENCE_WORDS or _PREVIOUS_TERM_RE.search(raw_lower)):
            scores["evaluate_expression"] += 12.0
        elif not only_exact and token_set & {"value", "values", "table", "plug", "substitute"}:
            scores["evaluate_expression"] += 8.0

        # -- Step checker --
        if not token_set & _NOT_STEP_WORDS and (
            token_set & _DERIVATION_WORDS
            or _OWN_STEPS_RE.search(raw_lower) is not None
            or (
                not token_set & _OTHER_OPERATION_WORDS
                and (
                    (token_set & _STEP_WORDS and token_set & _STEP_CHECK_WORDS)
                    or token_set & _EQUIVALENCE_WORDS
                    or (
                        token_set & _MISTAKE_WORDS
                        and _FROM_TO_RE.search(raw_lower) is not None
                        and _MATH_NOTATION_RE.search(raw_lower) is not None
                    )
                )
            )
        ):
            scores["check_steps"] += 10.0
        elif token_set & _NOT_STEP_WORDS and token_set & _EQUIVALENCE_WORDS:
            scores["check_steps"] -= 10.0  # the equivalent of 5 miles in km, equivalent fractions

        polar_curve = ToolSearchService._names_polar_curve(token_set, raw_lower)

        # -- Convert (unit vs coordinate) --
        if token_set & ({"convert", "change"} | _EQUIVALENCE_WORDS) and token_set & {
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
            token_set & {"convert", "change"}
            and token_set
            & {
                "polar",
                "cartesian",
                "coordinate",
                "coordinates",
                "rectangular",
            }
            and not polar_curve
        ):
            scores["convert_coordinates"] += 8.0

        # -- Polar curves r(θ) --
        if polar_curve:
            if token_set & {"delete", "remove", "erase"}:
                scores["delete_polar_function"] += 8.0
            elif token_set & _POLAR_UPDATE_VERBS and not _POLAR_CURVE_RE.search(raw_lower):
                # "update two cardioids", "change the polar plot to red": the verb says edit
                scores["update_polar_function"] += 8.0
                if token_set & _POLAR_DRAW_WORDS:
                    scores["draw_polar_function"] += 4.0
            elif (token_set & _POLAR_EDIT_WORDS) and not (
                token_set & _POLAR_DRAW_WORDS or _POLAR_CURVE_RE.search(raw_lower) or _names_new_polar_curve(raw_lower)
            ):
                # "make the cardioid blue", "set θ_max of f_polar to 4π"; not "draw it in red"
                # or "make a cardioid" (a new curve)
                scores["update_polar_function"] += 8.0
            else:
                scores["draw_polar_function"] += 8.0
        elif "polar" in token_set and token_set & {"point", "points", "grid", "coordinate", "coordinates"}:
            # "the point with polar coordinates r = 2, θ = π/3", "plot (2, π/3) in polar
            # coordinates", "a polar grid": a point or the grid, not a curve
            scores["draw_polar_function"] -= 6.0
            if not token_set & _POLAR_EDIT_WORDS:
                scores["update_polar_function"] -= 6.0
        parametric_words = token_set & {"parametric", "parametrically"}
        if not polar_curve and (parametric_words or _PARAMETRIC_RE.search(raw_lower)):
            # "plot a cardioid using x(t) = ..., y(t) = ...": the curve is named, but given
            # parametrically
            scores["draw_polar_function"] -= 6.0

        # -- Functions/plotting --
        if parametric_words:
            scores["draw_parametric_function"] += 6.0
        # Detect parametric-like patterns: x=f(t), y=g(t)  or  x(t)=..., y(t)=...
        if "x=" in raw_lower and "y=" in raw_lower and any(fn in raw_lower for fn in ("cos(t)", "sin(t)", "t*", "(t)")):
            scores["draw_parametric_function"] += 8.0
        elif _PARAMETRIC_RE.search(raw_lower) and _PARAMETRIC_Y_RE.search(raw_lower):
            # The same with spaces: "x(t) = 3*cos(t), y(t) = 2*sin(t)", "x = t^2, y = t"
            scores["draw_parametric_function"] += 8.0
        if token_set & {"piecewise", "rules"}:
            scores["draw_piecewise_function"] += 6.0
        # Detect piecewise patterns: "for x<..." or "when x>..." with multiple conditions
        # "for which x is x >= 2 and x^2 < 9" is an inequality to solve, not a piecewise rule
        piecewise_pattern = condition_rule and not solves_inequality
        if piecewise_pattern:
            scores["draw_piecewise_function"] += 6.0
        # "graph f(x)", "graph y = x^2", "graph sin(x)", "graph x squared" mean draw_function, not
        # graph theory. Notation is read from the raw query (the tokenizer drops "(", "=" and
        # one-letter words); piecewise definitions are left to draw_piecewise_function, and
        # shapes or charts given by an equation or coordinates to their own tools.
        if (
            "graph" in token_set
            and not (piecewise_pattern or token_set & {"piecewise", "rules"})
            and ToolSearchService._may_be_function_plot(token_set, raw_lower)
            and (token_set & _FUNCTION_NAME_WORDS or _FUNCTION_EQUATION_RE.search(raw_lower))
        ):
            scores["draw_function"] += 6.0
        graph_structure_query = (
            "graph" in token_set and ToolSearchService._describes_graph_structure(token_set, raw_query or raw_lower)
        ) or bool(token_set & {"node", "nodes"} and token_set & {"edge", "edges"})
        # "graph f(x)=..." pattern: "graph" + words suggesting a function equation
        if "graph" in token_set and not (graph_structure_query or token_set & _GRAPH_ANALYSIS_WORDS):
            # Boost function plotting when "graph" appears without graph-theory context
            scores["draw_function"] += 4.0
            scores["draw_piecewise_function"] += 2.0
            # Penalize graph-theory tools to avoid confusion
            scores["generate_graph"] -= 3.0
            scores["analyze_graph"] -= 3.0
            scores["delete_graph"] -= 3.0
        if token_set & {"curve", "plot"} and not (token_set & {"bar", "bars", "distribution"}):
            scores["draw_function"] += 3.0

        # -- Graph theory (only with graph-theory context) --
        if graph_structure_query:
            scores["generate_graph"] += 8.0
            scores["analyze_graph"] += 4.0
        elif (
            token_set & _CONNECT_WORDS
            and not token_set & _CONNECT_EXCLUDED_WORDS
            and (token_set & _CONNECT_OBJECT_WORDS or len(set(_POINT_NAME_RE.findall(raw_query)) - {"I"}) >= 2)
        ):
            # "connect A and B", "connect the points with segments": a segment
            scores["create_segment"] += 6.0
        if token_set & {"shortest", "bfs", "dfs", "mst", "topological", "spanning", "degree"}:
            scores["analyze_graph"] += 8.0
        if "graph" in token_set and token_set & {"analysis", "analyze", "statistics", "degree"}:
            scores["analyze_graph"] += 6.0

        # -- Inspection --
        if token_set & {"inspect", "relation", "relationship"}:
            scores["inspect_relation"] += 6.0

        # -- Workspace operations --
        if token_set & {"workspace", "project", "session"}:
            for name in ("save_workspace", "load_workspace", "list_workspaces", "delete_workspace"):
                scores[name] += 4.0
        if token_set & {"save", "persist", "store"}:
            scores["save_workspace"] += 5.0
        if token_set & {"load", "open", "restore"}:
            scores["load_workspace"] += 5.0
        if token_set & {"list", "inventory", "available", "names"}:
            scores["list_workspaces"] += 5.0

        # -- Canvas operations --
        if token_set & {"zoom", "viewport", "pan", "reframe", "narrow", "window"}:
            scores["zoom"] += 6.0
        if "reset" in token_set and token_set & {"canvas", "zoom", "view", "default"}:
            scores["reset_canvas"] += 6.0
        if token_set & {"wipe", "clean", "fresh"}:
            scores["clear_canvas"] += 8.0
            scores["reset_canvas"] += 4.0
        if token_set & {"grid"}:
            scores["set_grid_visible"] += 6.0

        # -- Labels --
        if token_set & {"text", "annotation", "note", "label", "annotate"}:
            scores["create_label"] += 5.0
        if token_set & {"delete"} and token_set & {"plot"}:
            scores["delete_plot"] += 6.0

        # -- Polygons --
        if token_set & {"triangle", "quadrilateral", "pentagon", "hexagon", "rectangle", "square"}:
            scores["create_polygon"] += 4.0
            scores["delete_polygon"] += 4.0
            scores["update_polygon"] += 4.0

        # -- Coordinate system --
        if token_set & {"polar", "cartesian"} and token_set & {"system", "mode", "switch"}:
            scores["set_coordinate_system"] += 6.0

        ToolSearchService._boost_parameter_tools(token_set, raw_query or raw_lower, scores)

        ToolSearchService._boost_implicit_tools(token_set, scores, raw_lower)

        # Simplify's +3 alone falls under RELATIVE_SCORE_CUTOFF of a function value's score
        # and behind the other area tools, so it scores one point under the leading tool
        if exact_alongside:
            leading = max(score for name, score in scores.items() if not name.startswith(DESTRUCTIVE_TOOL_PREFIXES))
            scores["simplify"] = max(scores["simplify"], leading - 1.0)

    # ------------------------------------------------------------------
    # API-based search (original implementation)
    # ------------------------------------------------------------------

    def _search_tools_api(
        self,
        query: str,
        model: Optional[AIModel] = None,
        max_results: int = 10,
    ) -> List[FunctionDefinition]:
        """Search for tools using the AI API (original implementation).

        Args:
            query: Description of what the user wants to accomplish.
            model: AI model to use for matching. Defaults to the instance
                default model, then to API_SEARCH_FALLBACK_MODEL.
            max_results: Maximum number of tools to return (1-20).

        Returns:
            List of matching tool definitions, ordered by relevance.
        """
        model = self._resolve_search_model(model)

        # Build the prompt
        tool_descriptions = self.build_tool_descriptions()
        prompt = self.TOOL_SELECTOR_PROMPT.format(
            tool_descriptions=tool_descriptions,
            query=query,
            max_results=max_results,
        )

        try:
            # Call the AI model
            request_kwargs = self._build_search_request(model, prompt)
            response = self.client.chat.completions.create(**request_kwargs)

            # Extract the response content
            content = response.choices[0].message.content
            if not content:
                _logger.warning("Tool search returned empty response")

            # Parse the JSON array of tool names
            tool_names = self._parse_tool_names(content) if content else []
            if not tool_names:
                # Fallback for non-compliant model outputs
                tool_names = self._fallback_tool_names(query, max_results)

            # Look up full definitions for each tool name (excluding meta-tools)
            matched_tools: List[FunctionDefinition] = []
            for name in tool_names:
                if name in EXCLUDED_FROM_SEARCH:
                    continue
                tool = self.get_tool_by_name(name)
                if tool is not None:
                    matched_tools.append(tool)
                    if len(matched_tools) >= max_results:
                        break

            _logger.info(f"Tool search for '{query}' found {len(matched_tools)} tools")
            return matched_tools

        except Exception as e:
            self.last_error = str(e)
            _logger.error(f"Tool search failed: {e}")
            fallback_names = self._fallback_tool_names(query, max_results)
            fallback_tools: List[FunctionDefinition] = []
            for name in fallback_names:
                tool = self.get_tool_by_name(name)
                if tool is not None:
                    fallback_tools.append(tool)
            return fallback_tools

    def _resolve_search_model(self, model: Optional[AIModel]) -> AIModel:
        """Pick the model for an API search: the given one, else the instance
        default, else the fallback. The fallback also replaces any model that
        rejects reasoning effort "none", and any non-OpenAI model when the
        service built its own OpenAI client (the active provider, e.g.
        Anthropic, had no OpenAI-compatible client to pass in)."""
        if model is None:
            model = self.default_model
        if model is None or model.id in _MODELS_REJECTING_NO_REASONING:
            return AIModel.from_identifier(API_SEARCH_FALLBACK_MODEL)
        if not self._client_supplied and model.provider != PROVIDER_OPENAI:
            return AIModel.from_identifier(API_SEARCH_FALLBACK_MODEL)
        return model

    @staticmethod
    def _build_search_request(model: AIModel, prompt: str) -> Dict[str, Any]:
        """Build the Chat Completions keyword arguments for an API search."""
        request_kwargs: Dict[str, Any] = {
            "model": model.id,
            "messages": [{"role": "user", "content": prompt}],
        }
        if model.is_reasoning_model and model.provider == PROVIDER_OPENAI:
            # OpenAI reasoning models on Chat Completions reject temperature and
            # max_tokens; a plain name lookup needs no reasoning.
            request_kwargs["reasoning_effort"] = "none"
            request_kwargs["max_completion_tokens"] = 500
        else:
            request_kwargs["temperature"] = 0.0  # Deterministic for consistent results
            request_kwargs["max_tokens"] = 500
        if model.provider == PROVIDER_LOCAL_AGENT:
            # Same reasoning effort as LocalAgent's chat requests; without one a
            # reasoning model can spend the whole 500 tokens thinking.
            from server.providers.local.reasoning_effort import get_configured_reasoning_effort

            effort = get_configured_reasoning_effort()
            if effort is not None:
                request_kwargs["extra_body"] = {"chat_template_kwargs": {"reasoning_effort": effort}}
        return request_kwargs

    @classmethod
    def _tokenize(cls, text: str) -> List[str]:
        # "limaçon" is one word, as "limacon"
        tokens = [t for t in re.findall(r"[a-z0-9_]+", text.lower().replace("ç", "c")) if t]
        return [t for t in tokens if t not in cls._STOPWORDS and len(t) > 1]

    @classmethod
    def _tool_score(cls, query_tokens: List[str], tool_name: str, description: str) -> float:
        if not query_tokens:
            return 0.0
        name_text = tool_name.lower().replace("_", " ")
        desc_text = description.lower()
        score = 0.0
        for token in query_tokens:
            if token == tool_name.lower():
                score += 8.0
            if token in name_text:
                score += 3.0
            if token in desc_text:
                score += 1.0
        # Intent boosts for common confusion clusters.
        if any(t in query_tokens for t in ("move", "shift", "translate")) and tool_name == "translate_object":
            score += 4.0
        if any(t in query_tokens for t in ("area", "shade", "region")) and tool_name in {
            "calculate_area",
            "create_colored_area",
            "create_region_colored_area",
        }:
            score += 2.0
        if any(t in query_tokens for t in ("distribution", "gaussian", "normal")) and tool_name == "plot_distribution":
            score += 4.0
        if (
            any(t in query_tokens for t in ("determinant", "eigenvalue", "matrix", "vector"))
            and tool_name == "evaluate_linear_algebra_expression"
        ):
            score += 4.0
        if any(t in query_tokens for t in ("undo", "redo", "history")) and tool_name in {"undo", "redo"}:
            score += 4.0
        return score

    @classmethod
    def _fallback_tool_names(cls, query: str, max_results: int) -> List[str]:
        query_tokens = cls._tokenize(query)
        scored: List[tuple[float, str]] = []
        for tool in FUNCTIONS:
            func = tool.get("function", {})
            name = func.get("name", "")
            if not name or name in EXCLUDED_FROM_SEARCH:
                continue
            description = func.get("description", "")
            score = cls._tool_score(query_tokens, name, description)
            if score > 0:
                scored.append((score, name))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [name for _, name in scored[:max_results]]

    @staticmethod
    def _extract_list_from_parsed(parsed: Any) -> List[str]:
        """Extract a list of strings from a parsed JSON value.

        Handles both direct arrays and objects with 'tools' key.
        """
        # Direct array
        if isinstance(parsed, list):
            return [str(item) for item in parsed if isinstance(item, str)]
        # Object with 'tools' key (e.g., {"tools": ["create_circle", ...]})
        if isinstance(parsed, dict):
            tools = parsed.get("tools")
            if isinstance(tools, list):
                return [str(item) for item in tools if isinstance(item, str)]
        return []

    @staticmethod
    def _parse_tool_names(content: str) -> List[str]:
        """Parse tool names from AI response.

        Handles various response formats including:
        - JSON arrays: ["tool1", "tool2"]
        - JSON objects: {"tools": ["tool1", "tool2"]}
        - Markdown code blocks with JSON
        """
        content = content.strip()

        # Try to extract JSON from markdown code blocks
        if "```" in content:
            parts = content.split("```")
            for part in parts:
                part = part.strip()
                if part.startswith("json"):
                    part = part[4:].strip()
                if part.startswith("[") or part.startswith("{"):
                    content = part
                    break

        # Try to parse as JSON (array or object)
        try:
            parsed = json.loads(content)
            result = ToolSearchService._extract_list_from_parsed(parsed)
            if result:
                return result
        except json.JSONDecodeError:
            pass

        # Fallback: try to find JSON array in the content
        start_idx = content.find("[")
        end_idx = content.rfind("]")
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            try:
                json_str = content[start_idx : end_idx + 1]
                parsed = json.loads(json_str)
                result = ToolSearchService._extract_list_from_parsed(parsed)
                if result:
                    return result
            except json.JSONDecodeError:
                pass

        # Fallback: try to find JSON object in the content
        start_idx = content.find("{")
        end_idx = content.rfind("}")
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            try:
                json_str = content[start_idx : end_idx + 1]
                parsed = json.loads(json_str)
                result = ToolSearchService._extract_list_from_parsed(parsed)
                if result:
                    return result
            except json.JSONDecodeError:
                pass

        _logger.warning(f"Could not parse tool names from: {content[:100]}")
        return []

    def search_tools_formatted(
        self,
        query: str,
        model: Optional[AIModel] = None,
        max_results: int = DEFAULT_SEARCH_RESULTS,
    ) -> Dict[str, Any]:
        """Search for tools and return formatted result for AI consumption.

        The result names the tools rather than repeating their schemas: the server
        loads the found tools into the request's tool list, which already carries
        each schema, while this result stays in the conversation history.

        Args:
            query: Description of what the user wants to accomplish.
            model: AI model to use for matching.
            max_results: Maximum number of tools to return.

        Returns:
            Dict with the found tool names under 'tools', plus 'count' and 'query'.
        """
        tools = self.search_tools(query, model, max_results)
        return {
            "tools": [tool["function"]["name"] for tool in tools],
            "count": len(tools),
            "query": query,
        }
