"""The scores of a local tool search."""

from __future__ import annotations

from typing import DefaultDict, Tuple

# Tool name -> score. Adding to a tool that has none starts from 0.
Scores = DefaultDict[str, float]


def penalize(scores: Scores, tools: Tuple[str, ...], amount: float) -> None:
    """Lower the tools' scores, dropping any that reach 0 (ranking stops at the first score <= 0)."""
    for tool in tools:
        if tool not in scores:
            continue
        scores[tool] -= amount
        if scores[tool] <= 0:
            del scores[tool]
