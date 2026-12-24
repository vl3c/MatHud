"""show_explanation: only wording that asks to be shown a reason, step by step, leads to it.

Its description mentions angles, lengths, areas and circles, so by its words it would turn up among the
tools for nearly every drawing. The rule therefore decides alone: the tool leads, or it is left out.
"""

from __future__ import annotations

import re

from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores

_TOOL = "show_explanation"

_SHOW = r"(?:show(?:ing|n|s)?|demonstrat\w*|illustrat\w*|visuali[sz]\w*|(?<!not )(?<!n't )see)"
_EXPLAIN = r"(?:expla(?:in\w*|nations?)|walk[- ]?throughs?)"
_EXPLANATION = r"(?:explanations?|walk[- ]?throughs?)"
_ON_CANVAS = r"(?:on|over|in|using|with) (?:the |this |my |a |our )?(?:canvas|drawing|figure|diagram|picture|sketch)"
_STEPS = r"step[- ]by[- ]step"
_POINTING = r"(?:highlight\w*|annotat\w*|arrows?|marks?|overlay)"
_REASON = r"(?:why|the reason|reasoning|proof|prove)"

_ASKS_TO_BE_SHOWN = re.compile(
    "|".join(
        (
            # "show me on the canvas why", but not "show the tangent and tell me why"
            rf"\b{_SHOW}\b(?:(?!\b(?:and|tell)\b).){{0,60}}\bwhy\b",
            rf"\b{_SHOW}\b.{{0,30}}\b{_EXPLANATION}\b",
            r"\b(?:walk(?:ing|s)?|tak(?:e|es|ing)|guid(?:e|es|ing)|lead(?:s|ing)?) (?:me|us|them|the user|user|someone) "
            r"through\b(?! (?:the |this |my |a )?(?:graph|tree|network)\b)",
            rf"\b{_EXPLAIN}\b.{{0,80}}\b{_ON_CANVAS}\b",
            rf"\b(?:visual(?:ly)?|graphical(?:ly)?|animated|guided)\b.{{0,20}}\b{_EXPLAIN}\b",
            rf"\b{_EXPLAIN}\b.{{0,60}}\b(?:visually|graphically)\b",
            rf"\b{_EXPLAIN}\b.{{0,60}}\b{_REASON}\b.{{0,60}}\b{_STEPS}\b",
            rf"\b{_EXPLAIN}\b.{{0,20}}\b{_STEPS}\b.{{0,20}}\b{_REASON}\b",
            rf"\b{_STEPS}\b.{{0,20}}\b{_EXPLAIN}\b.{{0,20}}\b{_REASON}\b",
            rf"\b{_EXPLAIN}\b (?:mode|layer|overlay)\b",
            # "highlight and explain", but not "highlight the shortest path and explain the result"
            rf"\b{_POINTING}\b (?:and |to )?{_EXPLAIN}\b",
            rf"\b{_POINTING}\b.{{0,40}}\b{_EXPLAIN}\b.{{0,20}}\b{_STEPS}\b",
            rf"\b{_EXPLAIN}\b.{{0,40}}\b(?:with|using|by)\b.{{0,20}}\b{_POINTING}\b",
            rf"\bannotat\w*\b.{{0,40}}\b{_EXPLANATION}\b",
            rf"\bvisual(?:ly)? {_REASON}\b",
            r"\b(?:prov(?:e|es|ing)|justify)\b.{0,60}\b(?:visually|graphically)\b",
            rf"\b{_EXPLAIN}\b (?:on|over|in|using|with) (?:the |this |my |a |our )?(?:graph|plot|curve)\b"
            rf".{{0,20}}\b{_REASON}\b",
            rf"\b{_SHOW}\b.{{0,20}}\b(?:proof|reasoning|derivation)\b.{{0,60}}\b(?:{_STEPS}|{_ON_CANVAS})\b",
            rf"\b{_SHOW}\b (?:me |us |the user )?(?:this|it|that)\b.{{0,30}}\b{_STEPS}\b",
        )
    )
)


def lead_with_explanation(query: SearchQuery, scores: Scores) -> None:
    """Put show_explanation first when it is asked for, and leave it out of every other result."""
    is_named = _TOOL in query.tokens
    scores.pop(_TOOL, None)
    if is_named or _ASKS_TO_BE_SHOWN.search(" ".join(query.lower.split())):
        scores[_TOOL] = max(scores.values(), default=0.0) + 1.0
