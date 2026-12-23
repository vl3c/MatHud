"""Parameters and their sliders."""

from __future__ import annotations

import re

from server.tool_search.intents.distributions import AMBIGUOUS_DISTRIBUTION_WORDS, DISTRIBUTION_NAME_WORDS
from server.tool_search.intents.vocabulary import PARAMETRIC_RE
from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores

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
    DISTRIBUTION_NAME_WORDS
    | AMBIGUOUS_DISTRIBUTION_WORDS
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


def boost_parameter_tools(query: SearchQuery, scores: Scores) -> None:
    """Sliders: creating, setting, animating, stopping and deleting parameters.

    "parameter" alone also names a distribution's, a fit's or a parametric curve's numbers:
    there it counts for nothing, and the parameter tools lose the points their names and
    descriptions earned. "slider" and "animate" always count, "sweep" except next to arcs and
    angles. Assignments and ranges match the query as written, since a parameter is a
    lowercase name (A is a point).
    """
    sliders = bool(query.words & _SLIDER_WORDS)
    other_sense = (
        bool(query.words & _OTHER_PARAMETER_CONTEXT)
        or bool(PARAMETRIC_RE.search(query.lower))
        or bool(_CURVE_PARAMETER_RE.search(query.lower))
    )
    parameters = bool(query.words & _PARAMETER_WORDS) and not other_sense
    sweep = bool(query.words & _SWEEP_WORDS) and not query.words & _SWEEP_OTHER_CONTEXT
    animation = (
        bool(query.words & _ANIMATION_WORDS)
        or sweep
        or bool(_PLAY_RE.match(query.raw))
        or bool(_BOUNCE_RE.search(query.lower))
    )
    ranged = bool(_PARAMETER_RANGE_RE.search(query.raw)) and not query.words & _RANGE_OTHER_CONTEXT
    assignment = bool(
        _PARAMETER_ASSIGNMENT_RE.match(query.raw)
        or _PARAMETER_SETTING_RE.match(query.raw)
        or _BARE_ASSIGNMENT_RE.match(query.raw)
    )
    deletion = bool(_PARAMETER_DELETE_RE.match(query.raw))
    if not (sliders or parameters or animation or ranged or assignment or deletion):
        if other_sense:
            for tool in _PARAMETER_TOOLS:
                scores.pop(tool, None)
        return
    if animation or ranged:
        scores["animate_parameter"] += 10.0
        scores["set_parameter"] += 4.0
    elif sliders and _STOP_ANIMATION_RE.search(query.lower):
        scores["animate_parameter"] += 10.0
    if sliders or parameters or assignment:
        # Above the create_* tools that "create" lifts: "create parameters a and b"
        scores["set_parameter"] += 12.0 if parameters and not sliders else 9.0
    if ((sliders or parameters) and query.words & _DELETE_WORDS) or deletion:
        scores["delete_parameter"] += 12.0
