"""Reads the equations and inequalities in x and y of a query."""

from __future__ import annotations

import re
from typing import List, Optional, Set, Tuple

from server.tool_search.intents.vocabulary import FUNCTION_DEFINITION_RE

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
IMPLICIT_EXCLUDED_WORDS = frozenset(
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
IMPLICIT_MEASURE_WORDS = frozenset(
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
GRAPH_VERBS = frozenset({"draw", "plot", "graph", "sketch", "show", "display"})
# Verbs that ask for the relation's picture even next to a measurement ("shade ... and find the
# corner points")
_DRAWING_VERBS = GRAPH_VERBS | {"shade", "fill", "color", "colour"}
# Words that make a relation sign in x alone a region to shade ("graph the inequality x > 2")
_REGION_WORDS = frozenset({"shade", "shaded", "shading", "region", "inequality", "inequalities", "feasible", "half"})


def implicit_intent(text: str) -> Optional[str]:
    """What a query draws: "curve" for an equation in x and y that is not y = f(x) (x^2 + y^2 = 25,
    x = y^2, 2x + 3y = 6, x = 3 alone), "region" when it gives an inequality in y (y > 2x + 1)
    or in x next to region words (shade x > 2), else None. Solving, systems, intersections,
    derivatives, distributions, parametric, polar and piecewise queries are left alone."""
    text = re.sub(r"\s+equals\s+", " = ", text)
    words = set(re.findall(r"[a-z]+", text))
    if not words & _IMPLICIT_PICTURE_WORDS or words & IMPLICIT_EXCLUDED_WORDS:
        return None
    if implicit_measuring(text) and not words & _DRAWING_VERBS:
        return None
    if re.search(r"\bp\s*\(|\b[xyr]\s*\(\s*[tθ]|\bθ|theta", text):
        return None
    relations = _relation_operands(text)
    if _is_vertical_line(text, relations, words):
        return "curve"
    has_equation = any(sign == "=" for _, sign, _ in relations)
    defines_function = bool(FUNCTION_DEFINITION_RE.search(text)) and any(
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
            if has_y or (has_x and (words & _REGION_WORDS or (words & GRAPH_VERBS and not has_equation))):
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
    if curve and "system" in words and not words & GRAPH_VERBS:
        return None  # "the system 2x + 3y = 7, x - y = 4": equations to solve
    return "curve" if curve else None


def implicit_measuring(text: str) -> bool:
    """Whether a query measures something: "the area of", "its perimeter", "how long"; not "how
    does x^2 + y^2 = 25 look"."""
    words = set(re.findall(r"[a-z]+", text))
    if words & {"look", "looks"}:
        words.discard("how")
    return bool(words & IMPLICIT_MEASURE_WORDS or _IMPLICIT_MEASURE_RE.search(text))


def explicit_function(text: str) -> bool:
    """Whether the query writes y = f(x) or f(x) = ... with x on the right and no y."""
    return any(
        sign == "="
        and re.fullmatch(r"y|[a-z]\(\s*x\s*\)", left)
        and _X_VARIABLE_RE.search(right)
        and not _Y_VARIABLE_RE.search(right)
        for left, sign, right in _relation_operands(text)
    )


def _is_vertical_line(text: str, relations: List[Tuple[str, str, str]], words: Set[str]) -> bool:
    """Whether a query draws a vertical line ("draw x = 3", "plot the vertical line x = -2 and
    call it v"): one relation x = number, a drawing verb, and no y or other math in the query."""
    if len(relations) != 1 or not words & GRAPH_VERBS or _Y_VARIABLE_RE.search(text):
        return False
    left, sign, right = relations[0]
    return (
        sign == "="
        and left == "x"
        and re.fullmatch(r"-?\d+(?:\.\d+)?", right) is not None
        and not re.search(r"[\^(]", text)
    )


def _relation_operands(text: str) -> List[Tuple[str, str, str]]:
    """(left operand, sign, right operand) around each relation sign of a query."""
    found: List[Tuple[str, str, str]] = []
    for match in _RELATION_SIGN_RE.finditer(text):
        before = text[: match.start()]
        after = text[match.end() :]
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
