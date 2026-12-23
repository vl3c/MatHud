"""Draws the path of a point (drawables/locus_curve.py): its sampled places, joined where the path goes on.

The places are math coordinates and do not depend on the view, so nothing is sampled here.
"""

from __future__ import annotations

from typing import Any, List, Tuple

from rendering.helpers.parametric_function_renderer import _build_stroke_style, _render_parametric_label
from rendering.helpers.shape_decorator import _manages_shape


@_manages_shape
def _stroke_runs(primitives: Any, runs: List[List[Tuple[float, float]]], stroke: Any) -> None:
    for run in runs:
        primitives.stroke_polyline(run, stroke)


def render_locus_helper(primitives: Any, locus: Any, coordinate_mapper: Any, style: Any) -> None:
    """Stroke the path, with its name near the first place on screen."""
    if locus.path is None:
        return
    runs = [[coordinate_mapper.math_to_screen(x, y) for x, y in run] for run in locus.path.runs]
    stroke = _build_stroke_style(locus, style)
    _stroke_runs(primitives, runs, stroke)
    width = float(getattr(coordinate_mapper, "canvas_width", 0) or 0) or float("inf")
    height = float(getattr(coordinate_mapper, "canvas_height", 0) or 0) or float("inf")
    visible = [place for run in runs for place in run if 0 <= place[0] <= width and 0 <= place[1] <= height]
    if visible:
        _render_parametric_label(primitives, locus, [visible], stroke, style)
