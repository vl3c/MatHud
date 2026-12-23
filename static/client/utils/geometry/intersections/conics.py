"""An ellipse with a circle or another ellipse."""

from __future__ import annotations

import math
from typing import Tuple, Union

from utils.geometry.intersections.curve_hits import curve_hits
from utils.geometry.intersections.curve_shapes import CONIC_SAMPLES, EllipseCurve
from utils.geometry.intersections.intersection_types import Found
from utils.geometry.intersections.lines_and_circles import append_arc_overlap
from utils.geometry.intersections.shapes import CircleShape, EllipseShape
from utils.geometry.intersections.tolerances import ON_OBJECT_TOLERANCE, TWO_PI, coincidence_tolerance


def conic_conic(low: Union[CircleShape, EllipseShape], ellipse: EllipseShape) -> Found:
    """Walk an ellipse once around and find where the other conic's implicit value is zero."""
    if _same_conic(low, ellipse):
        return _same_conic_overlap(low, ellipse)
    other: Union[CircleShape, EllipseShape]
    if isinstance(low, CircleShape):
        curve, other = EllipseCurve(ellipse), low
    else:
        curve, other = EllipseCurve(low), ellipse
    # Run a little past a full turn so a root or tangency at angle 0 is inside the range
    pad = 4.0 * TWO_PI / CONIC_SAMPLES
    # Distinct conics share at most four points: a stretch where they agree to rounding
    # (nearly equal ellipses) is a tangency, not an overlap
    return curve_hits(curve, other, -pad, TWO_PI + pad, runs_touch=True)


def _same_conic(a: Union[CircleShape, EllipseShape], b: EllipseShape) -> bool:
    """Same centre and same quadratic form (any rotation that maps the ellipse onto itself)."""
    size = max(_conic_size(a), _conic_size(b))
    if math.hypot(a.cx - b.cx, a.cy - b.cy) > coincidence_tolerance(size, a.cx, a.cy, b.cx, b.cy):
        return False
    form_a = _circle_form(a) if isinstance(a, CircleShape) else a.quadratic_form()
    form_b = b.quadratic_form()
    size = max(abs(value) for value in form_a + form_b)
    return all(abs(p - q) <= ON_OBJECT_TOLERANCE * size for p, q in zip(form_a, form_b))


def _conic_size(conic: Union[CircleShape, EllipseShape]) -> float:
    return conic.r if isinstance(conic, CircleShape) else max(conic.rx, conic.ry)


def _circle_form(circle: CircleShape) -> Tuple[float, float, float]:
    inverse = 1.0 / (circle.r * circle.r)
    return (inverse, 0.0, inverse)


def _same_conic_overlap(a: Union[CircleShape, EllipseShape], b: EllipseShape) -> Found:
    found = Found()
    if isinstance(a, CircleShape) and a.is_arc:
        append_arc_overlap(found, a, a.arc_start or 0.0, a.arc_sweep or 0.0)
    else:
        found.overlaps.append({"kind": "ellipse"})
    return found
