"""Checking a derivation, or whether two expressions are equal."""

from __future__ import annotations

import re

from server.tool_search.intents.vocabulary import NOT_STEP_WORDS
from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores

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
EQUIVALENCE_WORDS = frozenset({"equivalent", "equivalence"})
_MISTAKE_WORDS = frozenset({"mistake", "mistakes", "wrong", "error"})
_FROM_TO_RE = re.compile(r"\bfrom\b.+\bto\b")
_MATH_NOTATION_RE = re.compile(r"[\^*/(]")


def boost_step_checker(query: SearchQuery, scores: Scores) -> None:
    """check_steps for a derivation, an equivalence or a mistake to find."""
    if not query.words & NOT_STEP_WORDS and (
        query.words & _DERIVATION_WORDS
        or _OWN_STEPS_RE.search(query.lower) is not None
        or (
            not query.words & _OTHER_OPERATION_WORDS
            and (
                (query.words & _STEP_WORDS and query.words & _STEP_CHECK_WORDS)
                or query.words & EQUIVALENCE_WORDS
                or (
                    query.words & _MISTAKE_WORDS
                    and _FROM_TO_RE.search(query.lower) is not None
                    and _MATH_NOTATION_RE.search(query.lower) is not None
                )
            )
        )
    ):
        scores["check_steps"] += 10.0
    elif query.words & NOT_STEP_WORDS and query.words & EQUIVALENCE_WORDS:
        scores["check_steps"] -= 10.0  # the equivalent of 5 miles in km, equivalent fractions
