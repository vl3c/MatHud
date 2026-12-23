"""Checking a derivation, or whether two expressions are equal."""

from __future__ import annotations

import re
from typing import Set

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
    | {"correct", "valid", "follow", "follows", "right", "ok", "okay"}
)
EQUIVALENCE_WORDS = frozenset({"equivalent", "equivalence"})
_MISTAKE_WORDS = frozenset({"mistake", "mistakes", "wrong", "error"})
# A solved equation or inequality to check: "check my solution of 2x+1=5", "is my answer
# right?", "where did I go wrong solving x^2 = 4x", "did I lose a root". Solving one and then
# checking the result ("solve ... and check the solution") stays with solve.
_SOLVED_WORK_RE = re.compile(
    r"\b(?:my|your|his|her|their|this|worked|student['’]?s?)\s+(?:worked\s+|own\s+|equation\s+)?"
    r"(?:solutions?|solving|work|homework)\b"
    r"|\b(?:i|we)\s+(?:have\s+)?solved?\b"
)
# "my answer" may be a probability or a length: only beside an equation
_OWN_ANSWER_RE = re.compile(r"\b(?:my|your|his|her|their|this|student['’]?s?)\s+answers?\b")
_EQUATION_WORD_RE = re.compile(r"\b(?:equation|inequality|inequalities)\b")
# "can I divide both sides of x^2 = 3x by x?", "I squared both sides"
_BOTH_SIDES_RE = re.compile(
    r"\b(?:divid(?:e|ed|ing)|cancel(?:l?ed|l?ing)?|multipl(?:y|ied|ying)|squar(?:e|ed|ing)|root|log(?:arithm)?s?|ln)\b"
    r".*\bboth\s+sides\b(?!\s+of\s+(?:the|a|this)\s+(?!equation|inequality))"
)
_MISTAKE_QUESTION_RE = re.compile(
    r"\b(?:which|what)\s+line\s+(?:is|was)\s+(?:wrong|incorrect)\b"
    r"|\bwhere\s+(?:did|do|have|does)\s+\S+(?:\s+\S+)?\s+(?:go|went|gone)\s+wrong\b"
    r"|\bwhat\s+did\s+(?:i|we)\s+do\s+wrong\b"
    r"|\b(?:i|we)\s+(?:divided?|flip(?:ped)?|turn(?:ed)?)\s+(?:by|the\s+(?:inequality\s+)?sign|the\s+inequality)\b"
    r"|\b(?:mistake|error)s?\s+(?:in\s+)?solving\b"
    # a root lost or gained on the way
    r"|\b(?:lose|lost|losing|introduced?|gain(?:ed)?)\s+(?:a|an|any|the|some)?\s*(?:extraneous\s+)?(?:roots?|solutions?)\b"
)
_SOLVE_REQUEST_RE = re.compile(
    r"^\W*(?:please\s+|can\s+you\s+|help\s+me\s+)*(?:solve|shade|plot|draw|graph|find\s+(?!.*\b(?:mistakes?|errors?)\b))\b"
)
_WORK_CHECK_WORDS = _STEP_CHECK_WORDS | {"correctly", "review", "grade", "mark"}
# What else may be checked or be wrong
_OTHER_OBJECT_WORDS = frozenset(
    {"triangle", "triangles", "polygon", "polygons", "circle", "circles", "point", "points", "graph", "graphs"}
    | {"drawing", "canvas", "workspace", "workspaces", "save", "load", "undo", "label", "labels", "system"}
    | {"regression", "deviation", "mean", "margin", "concentration", "vertex", "segment", "angle", "vector", "shape"}
    | {"probability", "slope", "distance", "length", "volume", "perimeter", "rectangle"}
)
_SOLVING_WORDS = frozenset({"solve", "solving", "expand", "factor", "evaluate", "calculate"})
_OTHER_SUBJECT_WORDS = _OTHER_OBJECT_WORDS | (_OTHER_OPERATION_WORDS - _SOLVING_WORDS)
# Between two statements of a derivation, and the sign of one
_STATEMENT_BREAK_RE = re.compile(r",|;|->|=>|→|⇒|\b(?:so|then|therefore|follows?|for|means|implies|gives)\b")
_RELATION_SIGN_RE = re.compile(r"[=<>≤≥≈]")
_BARE_VALUE_RE = re.compile(r"(?<![\d^*/+\-])(?<![*/+\-] )\b[a-z]\s*=\s*-?[\d.]+\s*$")
# A letter alone (the x of 2x too), not the words "a" and "I" nor the number e
_LETTER_RE = re.compile(r"(?<![a-z])(?:[b-df-hj-z](?![a-z])|a(?=\s*(?:[=<>≤≥^*/+),;-]|$)))")
# A formula solved for another letter: "did I rearrange A = b*h/2 to h = 2A/b correctly?"
_REARRANGED_RE = re.compile(
    r"\b(?:i|we|my|your|his|her|their|the|this|student['’]?s?)\s+(?:formula\s+)?"
    r"(?:rearrang(?:e|ed|ing|ements?)|transpos(?:e|ed|ing|itions?)|isolated?|made\s+\w+\s+the\s+subject)\b"
    r"|\bformula\s+(?:rearrangement|transposition)\b"
)
# Between a formula and what was made of it: "A = b*h/2 to h = 2A/b", "v = u + at, so t = ..."
_LEADS_TO_RE = re.compile(
    r"\b(?:to|into|so|then|therefore|hence|gets?|got|gives?|implies|means|becomes|follows?\s+from|from)\b|->|=>|→|⇒"
)
_FORMULA_BREAK_RE = re.compile(r",|;|\b(?:have|is|if|and|does|correct|right)\b|[?:]")
_FORMULA_WORDS_RE = re.compile(r"\b(?:sqrt|cbrt|sin|cos|tan|exp|log|ln|abs|pi)\b")
_SHORT_NAME_RE = re.compile(r"(?<![a-z])[a-z]{1,3}(?![a-z])")
# What two equations with the same letters may be beside a rearrangement
_OTHER_EQUATION_WORDS = frozenset(
    {"line", "lines", "curve", "curves", "function", "functions", "parabola", "parabolas", "plane", "planes"}
    | {"ellipse", "ellipses", "hyperbola", "hyperbolas", "asymptote", "asymptotes", "sphere", "spheres"}
    | {"parallel", "perpendicular", "intersect", "intersects", "intersection", "cross", "meet"}
    | {"slider", "sliders", "fit", "data", "matrix", "matrices", "simultaneous", "consistent", "integers"}
)
_FROM_TO_RE = re.compile(r"\bfrom\b.+\bto\b")
_MATH_NOTATION_RE = re.compile(r"[\^*/(]")


def checks_a_solution(query: SearchQuery) -> bool:
    """Whether a query asks if a solved equation or inequality is right, or where it went wrong."""
    if query.words & _OTHER_SUBJECT_WORDS or _SOLVE_REQUEST_RE.search(query.lower) is not None:
        return False
    if _MISTAKE_QUESTION_RE.search(query.lower) is not None:
        return True
    if _BOTH_SIDES_RE.search(query.lower) is not None:
        return True
    if not query.words & _OTHER_EQUATION_WORDS:
        if query.words & (_WORK_CHECK_WORDS | {"find"}) and _REARRANGED_RE.search(query.lower) is not None:
            return True
        if query.words & _WORK_CHECK_WORDS and _shows_rearrangement(query.lower):
            return True
    if _OWN_ANSWER_RE.search(query.lower) is not None and _names_an_equation(query.lower):
        return bool(query.words & _WORK_CHECK_WORDS)
    if _SOLVED_WORK_RE.search(query.lower) is not None:
        return bool(query.words & _WORK_CHECK_WORDS)
    return bool(query.words & _STEP_CHECK_WORDS) and _shows_derivation(query.lower)


def _names_an_equation(text: str) -> bool:
    if _EQUATION_WORD_RE.search(text) is not None:
        return True
    return _RELATION_SIGN_RE.search(text) is not None and _LETTER_RE.search(text) is not None


def _shows_derivation(text: str) -> bool:
    """Whether a text has equations in one unknown one after the other: "2x+1=5, 2x=4", "x^2 = 9
    so x = 3"; not values ("a = 3, b = 4", "x = 1, x = 3") nor two curves ("y = 2x, y = x^2")."""
    statements = [part for part in _STATEMENT_BREAK_RE.split(text) if _RELATION_SIGN_RE.search(part)]
    if len(statements) < 2 or all(_BARE_VALUE_RE.search(part) for part in statements):
        return False
    return len({letter for part in statements for letter in _LETTER_RE.findall(part)}) == 1


def _shows_rearrangement(text: str) -> bool:
    """Whether a text leads from one formula to another that shares three letters: "v = u + at,
    so t = (v - u)/a". Two formulas side by side are a system or two curves."""
    for link in _LEADS_TO_RE.finditer(text):
        before = [part for part in _FORMULA_BREAK_RE.split(_LEADS_TO_RE.sub(",", text[: link.start()])) if "=" in part]
        after = [part for part in _FORMULA_BREAK_RE.split(_LEADS_TO_RE.sub(",", text[link.end() :])) if "=" in part]
        if link.group(0) == "from" and not before and len(after) >= 2:
            before, after = after[:1], after[1:]  # from F = m*a we get a = F/m
        if before and after and len(_letters_of(before[-1]) & _letters_of(after[0])) >= 3:
            return True
    return False


def _letters_of(formula: str) -> Set[str]:
    names = _SHORT_NAME_RE.findall(_FORMULA_WORDS_RE.sub(" ", formula))
    return {letter for name in names for letter in name}


def _lists_values(text: str) -> bool:
    """Whether a text gives values to several letters: "a = 2, b = 3, so a + b = ?"."""
    values = [match.group(0) for match in map(_BARE_VALUE_RE.search, _STATEMENT_BREAK_RE.split(text)) if match]
    return len({value.strip()[0] for value in values}) > 1


def boost_step_checker(query: SearchQuery, scores: Scores) -> None:
    """check_steps for a derivation, an equivalence, a solution to check or a mistake to find."""
    if checks_a_solution(query):
        scores["check_steps"] += 24.0
        scores["solve"] -= 8.0  # "solve", "solution" and the equation name the work, not the request
    elif not query.words & NOT_STEP_WORDS and (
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
    elif not query.words & _WORK_CHECK_WORDS and _lists_values(query.lower):
        scores["check_steps"] -= 10.0  # a = 2, b = 3, so a + b = ?
