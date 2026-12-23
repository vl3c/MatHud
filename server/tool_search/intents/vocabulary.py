"""Words and patterns that more than one topic reads."""

from __future__ import annotations

import re

from server.tool_search.query import SearchQuery

# run_tests is only offered when the query mentions tests.
TEST_QUERY_WORDS = frozenset({"test", "tests", "testing"})
# [1, 2, ...: a list of numbers
NUMBER_LIST_RE = re.compile(r"\[\s*[-+.]?\d")
# "y = ..." or "f(x) = ..." is a function even when the query also mentions points
# ("graph y = sin(x) and mark the points where it crosses zero").
FUNCTION_DEFINITION_RE = re.compile(r"(?:^|[^\w(])(?:y|[a-z]\(\s*[a-z]\s*\))\s*=")
# Function names and notation that make "graph" a function plot (draw_function).
FUNCTION_NAME_WORDS = frozenset({"sin", "cos", "exp", "ln", "log", "squared", "cubed"})
FUNCTION_EQUATION_RE = re.compile(r"\b[a-z]\(\s*[a-z]\s*\)|[=^]")
# x(t) = ... or x = ... t ...: a curve given by x and y in t
PARAMETRIC_RE = re.compile(r"\bx\s*\(\s*t\s*\)|\bx\s*=[^,;]*\bt\b")
# Shapes, constructions, graphs, units and fractions: neither a derivation nor a sum of terms
NOT_STEP_WORDS = frozenset(
    {"triangle", "triangles", "polygon", "polygons", "rectangle", "square", "quadrilateral", "circle", "circles"}
    | {"segment", "segments", "line", "lines", "vector", "vectors", "angle", "angles", "point", "points"}
    | {"construct", "construction", "constructions", "congruent", "similar", "shape", "shapes"}
    | {"graph", "graphs", "vertex", "vertices", "edge", "edges", "node", "nodes"}
    | {"unit", "units", "miles", "km", "kilometers", "meters", "inches", "feet", "celsius", "fahrenheit"}
    | {"fraction", "fractions"}
)


def wants_exact_answer(query: SearchQuery) -> bool:
    """Whether a query asks for an exact answer, a fraction or a radical, instead of decimals."""
    return bool(query.words & {"exact", "fraction", "fractions", "radical"})
