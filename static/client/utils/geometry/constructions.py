"""Where a construction puts its points and circles: one formula per construction, as pure functions.

``CONSTRUCTIONS`` maps the name of a construction (``midpoint``, ``circumcircle``, ...) to its
rule. The construction tools place new objects with it, and ConstructionFollower computes the
same formula again when an input moves, so placing and following cannot disagree.

Coordinates in, coordinates out: an input is a point's (x, y); an output is a point's (x, y)
or a circle's (radius,). Tangents and intersections also take curves, as the drawables, which are
only read for their math. A formula raises ValueError, with the reason, where the construction does
not exist (the circumcircle of three points on one line).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from expressions.parameter_expressions import evaluate_definition
from utils.geometry.followed_intersections import (
    are_two_figures,
    intersection_place,
    mirrored_identity,
)
from utils.geometry.points import EPSILON, perpendicular_foot
from utils.geometry.points_on_curves import POINT_CURVES, is_graph, is_round, place_on_curve, slid_parameter
from utils.geometry.polygons import circumcenter, incenter_and_inradius
from utils.geometry.tangents import TANGENT_CURVES, parameter_of_contact, tangent_at

Vec = Tuple[float, float]
Values = Tuple[float, ...]
Params = Mapping[str, Any]
# A point's (x, y), or a curve's drawable
Input = Any

# Total length of a constructed line segment, in math units, when the call gives none
DEFAULT_CONSTRUCTION_LENGTH = 6.0


@dataclass(frozen=True)
class ConstructionRule:
    """One construction.

    Attributes:
        inputs: How many points it is computed from; 0 when ``accepts`` decides.
        outputs: The classes of the objects it places.
        compute: The outputs for the inputs and the parameters; raises ValueError where there are none.
        interchangeable: Groups of inputs whose order does not matter, by position.
        refit: The parameters that would give outputs somebody moved, as candidates to try with
            ``compute``: a perpendicular bisector made longer about its middle is still one.
        slide: The parameters nearest to where somebody moved an output to, for one that never
            leaves its construction, such as a point on a curve; None where it has a fixed place.
        accepts: Whether it can be computed from objects of these classes, for one that also
            takes curves.
    """

    inputs: int
    outputs: Tuple[str, ...]
    compute: Callable[[Sequence[Input], Params], List[Values]]
    interchangeable: Tuple[Tuple[int, ...], ...]
    refit: Optional[Callable[[Sequence[Input], Sequence[Values], Params], List[Dict[str, Any]]]] = None
    slide: Optional[Callable[[Sequence[Input], Sequence[Values], Params], Optional[Dict[str, Any]]]] = None
    accepts: Optional[Callable[[Sequence[str]], bool]] = None

    def fits(self, class_names: Sequence[str]) -> bool:
        """Whether inputs of these classes are what it is computed from."""
        if self.accepts is not None:
            return self.accepts(class_names)
        return list(class_names) == ["Point"] * self.inputs


def input_values(inputs: Sequence[Any]) -> List[Input]:
    """What a formula takes for these objects: a point's (x, y); any other object is read as it is."""
    return [(part.x, part.y) if part.get_class_name() == "Point" else part for part in inputs]


def unit_vector(start: Vec, end: Vec) -> Vec:
    """The direction from start to end.

    Raises:
        ValueError: If the points coincide
    """
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if length == 0.0 or not math.isfinite(length):
        raise ValueError("the two points of the line are at the same place")
    return dx / length, dy / length


def bisector_direction(vertex: Vec, arm1: Vec, arm2: Vec) -> Tuple[Vec, bool]:
    """Unit vector from the vertex along the angle bisector, and whether the angle is straight.

    The bisector of a straight angle is perpendicular to its arms, on the side
    counterclockwise from the first arm, where the angle's arc is drawn.

    Raises:
        ValueError: If an arm has zero length
    """
    if arm1 == vertex or arm2 == vertex:
        raise ValueError("an arm of the angle has zero length")
    (u1x, u1y), (u2x, u2y) = unit_vector(vertex, arm1), unit_vector(vertex, arm2)
    cross = u1x * u2y - u1y * u2x
    dot = u1x * u2x + u1y * u2y
    if dot < 0 and abs(cross) <= EPSILON:
        return (-u1y, u1x), True
    bx, by = u1x + u2x, u1y + u2y
    length = math.hypot(bx, by)
    return (bx / length, by / length), False


def _centered_ends(center: Vec, direction: Vec, params: Params) -> List[Values]:
    """Both ends of a segment of the wanted length centred on a point; ``mirrored`` swaps them."""
    half = _length(params) / 2 * _side(params)
    (cx, cy), (ux, uy) = center, direction
    return [(cx - ux * half, cy - uy * half), (cx + ux * half, cy + uy * half)]


def _length(params: Params) -> float:
    return float(params.get("length") or DEFAULT_CONSTRUCTION_LENGTH)


def _side(params: Params) -> int:
    return -1 if params.get("mirrored") else 1


def _midpoint(inputs: Sequence[Vec], params: Params) -> List[Values]:
    (ax, ay), (bx, by) = inputs
    return [((ax + bx) / 2, (ay + by) / 2)]


def _perpendicular_bisector_line(inputs: Sequence[Vec]) -> Tuple[Vec, Vec]:
    a, b = inputs
    ux, uy = unit_vector(a, b)
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), (-uy, ux)


def _perpendicular_bisector(inputs: Sequence[Vec], params: Params) -> List[Values]:
    return _centered_ends(*_perpendicular_bisector_line(inputs), params)


def _parallel_direction(inputs: Sequence[Vec]) -> Tuple[Vec, Vec]:
    through, a, b = inputs
    return through, unit_vector(a, b)


def _parallel_line(inputs: Sequence[Vec], params: Params) -> List[Values]:
    return _centered_ends(*_parallel_direction(inputs), params)


def _perpendicular_foot(inputs: Sequence[Vec], params: Params) -> List[Values]:
    point, a, b = inputs
    unit_vector(a, b)
    return [perpendicular_foot(*point, *a, *b)]


def _angle_bisector(inputs: Sequence[Vec], params: Params) -> List[Values]:
    vertex, arm1, arm2 = inputs
    (dx, dy), straight = bisector_direction(vertex, arm1, arm2)
    if straight:
        side = _side(params)
    else:  # the bisector of a reflex angle points away from the smaller angle
        side = -1 if params.get("reflex") else 1
    length = _length(params) * side
    return [(vertex[0] + dx * length, vertex[1] + dy * length)]


def _circumcircle(inputs: Sequence[Vec], params: Params) -> List[Values]:
    a, b, c = inputs
    try:
        cx, cy, radius = circumcenter(*a, *b, *c)
    except ValueError:
        raise ValueError("the three points are on one line")
    return [(cx, cy), (radius,)]


def _incircle(inputs: Sequence[Vec], params: Params) -> List[Values]:
    a, b, c = inputs
    try:
        cx, cy, radius = incenter_and_inradius(*a, *b, *c)
    except ValueError:
        raise ValueError("the three points are on one line")
    return [(cx, cy), (radius,)]


def _tangent_line(inputs: Sequence[Input], params: Params) -> List[Values]:
    contact, direction = tangent_at(inputs[0], parameter_of(params))
    return _centered_ends(contact, direction, params)


def _normal_line(inputs: Sequence[Input], params: Params) -> List[Values]:
    contact, (ux, uy) = tangent_at(inputs[0], parameter_of(params))
    return _centered_ends(contact, (-uy, ux), params)


def parameter_of(params: Params) -> float:
    """The place on the curve: a number, or an expression in parameters at their present values."""
    given = params.get("parameter") or 0.0
    if not isinstance(given, str):
        return float(given)
    value: Optional[float] = evaluate_definition(given)
    if value is None:
        raise ValueError(f"{given} is not a finite real number now")
    return value


def _intersection(inputs: Sequence[Input], params: Params) -> List[Values]:
    return [intersection_place(inputs, params)]


def _refit_perpendicular_bisector(
    inputs: Sequence[Vec], outputs: Sequence[Values], params: Params
) -> List[Dict[str, Any]]:
    return _refit_centered(_perpendicular_bisector_line(inputs)[1], outputs, params)


def _refit_parallel_line(inputs: Sequence[Vec], outputs: Sequence[Values], params: Params) -> List[Dict[str, Any]]:
    return _refit_centered(_parallel_direction(inputs)[1], outputs, params)


def _refit_centered(direction: Vec, outputs: Sequence[Values], params: Params) -> List[Dict[str, Any]]:
    (x1, y1), (x2, y2) = outputs
    along = (x2 - x1) * direction[0] + (y2 - y1) * direction[1]
    return [dict(params, length=abs(along), mirrored=along < 0)] if along else []


def _refit_angle_bisector(inputs: Sequence[Vec], outputs: Sequence[Values], params: Params) -> List[Dict[str, Any]]:
    (vx, vy), (x, y) = inputs[0], outputs[0]
    length = math.hypot(x - vx, y - vy)
    return [dict(params, length=length, mirrored=mirrored) for mirrored in (False, True)] if length else []


def _refit_tangent_line(inputs: Sequence[Input], outputs: Sequence[Values], params: Params) -> List[Dict[str, Any]]:
    return _refit_at_contact(inputs, outputs, params, normal=False)


def _refit_normal_line(inputs: Sequence[Input], outputs: Sequence[Values], params: Params) -> List[Dict[str, Any]]:
    return _refit_at_contact(inputs, outputs, params, normal=True)


def _refit_at_contact(
    inputs: Sequence[Input], outputs: Sequence[Values], params: Params, normal: bool
) -> List[Dict[str, Any]]:
    """The tangent or normal whose point of contact is the middle of the moved segment.

    A place given by a slider keeps it: x = a becomes x = a + 2 when the whole figure moves by 2.
    """
    (x1, y1), (x2, y2) = outputs
    given, parameter = params.get("parameter"), parameter_of_contact(inputs[0], ((x1 + x2) / 2, (y1 + y2) / 2))
    if parameter is not None and not isinstance(given, str):
        params = {**params, "parameter": parameter}
    elif parameter is not None and inputs[0].get_class_name() == "Function":
        params = _shifted(params, parameter - parameter_of(params))
    ux, uy = tangent_at(inputs[0], parameter_of(params))[1]
    return _refit_centered((-uy, ux) if normal else (ux, uy), outputs, params)


def _shifted(params: Params, by: float) -> Dict[str, Any]:
    """The parameters with an expression that is larger by a number: a becomes a + 2."""
    shift = round(by, 10)
    if not shift:
        return dict(params)
    return {**params, "parameter": f"{params['parameter']} {'-' if shift < 0 else '+'} {abs(shift):.10g}"}


def _turned(params: Params, by: float) -> Dict[str, Any]:
    """The parameters with an angle that is larger by at most half a turn: a becomes a + pi/2."""
    by = (by + math.pi) % (2 * math.pi) - math.pi
    twelfths = round(12 * by / math.pi)
    if twelfths == 0 or abs(by - twelfths * math.pi / 12) > 1e-9:
        return _shifted(params, by)
    common = math.gcd(twelfths, 12)
    times, over = abs(twelfths) // common, 12 // common
    turn = ("pi" if times == 1 else f"{times}*pi") + ("" if over == 1 else f"/{over}")
    return {**params, "parameter": f"{params['parameter']} {'-' if twelfths < 0 else '+'} {turn}"}


def _point_on_curve(inputs: Sequence[Input], params: Params) -> List[Values]:
    return [place_on_curve(inputs, parameter_of(params))]


def _refit_point_on_curve(inputs: Sequence[Input], outputs: Sequence[Values], params: Params) -> List[Dict[str, Any]]:
    """Another place on the curve, as after a graph moved by 2: x = 1 becomes x = 3, and x = a becomes x = a + 2."""
    x, y = outputs[0]
    present = parameter_of(params)
    slid = slid_parameter(inputs, (x, y), present)
    if not isinstance(params.get("parameter"), str):
        return [{**params, "parameter": slid}]
    if is_graph(inputs):
        return [_shifted(params, slid - present)]
    if is_round(inputs):
        return [_turned(params, slid - present)]
    return []


def _slide_point_on_curve(
    inputs: Sequence[Input], outputs: Sequence[Values], params: Params
) -> Optional[Dict[str, Any]]:
    """Nearest to where the point was moved, unless a slider gives its place."""
    given = params.get("parameter") or 0.0
    if isinstance(given, str):
        return None
    x, y = outputs[0]
    return {**params, "parameter": slid_parameter(inputs, (x, y), float(given))}


def _refit_intersection(inputs: Sequence[Input], outputs: Sequence[Values], params: Params) -> List[Dict[str, Any]]:
    return [mirrored_identity(params)]


def _is_point_curve(class_names: Sequence[str]) -> bool:
    """A curve, or the two ends of a segment."""
    return list(class_names) == ["Point", "Point"] or (len(class_names) == 1 and class_names[0] in POINT_CURVES)


def _is_tangent_curve(class_names: Sequence[str]) -> bool:
    return len(class_names) == 1 and class_names[0] in TANGENT_CURVES


CONSTRUCTIONS: Dict[str, ConstructionRule] = {
    "midpoint": ConstructionRule(2, ("Point",), _midpoint, ((0, 1),)),
    "perpendicular_bisector": ConstructionRule(
        2, ("Point", "Point"), _perpendicular_bisector, ((0, 1),), refit=_refit_perpendicular_bisector
    ),
    "perpendicular_foot": ConstructionRule(3, ("Point",), _perpendicular_foot, ((1, 2),)),
    "angle_bisector": ConstructionRule(3, ("Point",), _angle_bisector, ((1, 2),), refit=_refit_angle_bisector),
    "parallel_line": ConstructionRule(3, ("Point", "Point"), _parallel_line, ((1, 2),), refit=_refit_parallel_line),
    "circumcircle": ConstructionRule(3, ("Point", "Circle"), _circumcircle, ((0, 1, 2),)),
    "incircle": ConstructionRule(3, ("Point", "Circle"), _incircle, ((0, 1, 2),)),
    "tangent_line": ConstructionRule(
        0, ("Point", "Point"), _tangent_line, (), refit=_refit_tangent_line, accepts=_is_tangent_curve
    ),
    "normal_line": ConstructionRule(
        0, ("Point", "Point"), _normal_line, (), refit=_refit_normal_line, accepts=_is_tangent_curve
    ),
    "point_on_curve": ConstructionRule(
        0,
        ("Point",),
        _point_on_curve,
        (),
        refit=_refit_point_on_curve,
        slide=_slide_point_on_curve,
        accepts=_is_point_curve,
    ),
    "intersection": ConstructionRule(
        0, ("Point",), _intersection, (), refit=_refit_intersection, accepts=are_two_figures
    ),
}


def compute_construction(op: str, inputs: Sequence[Input], params: Params) -> List[Values]:
    """What the construction places for these inputs.

    Raises:
        ValueError: If it does not exist there (the message says why, for the middle of a
            sentence), or its numbers are not finite, or a circle would have no radius
    """
    outputs = CONSTRUCTIONS[op].compute(inputs, params)
    for values in outputs:
        if not all(math.isfinite(value) for value in values) or (len(values) == 1 and values[0] <= 0):
            raise ValueError("the result is not finite")
    return outputs


def figure_size(points: Sequence[Values]) -> float:
    """The larger side of the box around the points."""
    pairs = [values for values in points if len(values) == 2]
    if not pairs:
        return 0.0
    xs, ys = [x for x, _ in pairs], [y for _, y in pairs]
    return max(max(xs) - min(xs), max(ys) - min(ys))


def same_places(first: Sequence[Optional[Values]], second: Sequence[Optional[Values]], tolerance: float) -> bool:
    """Whether the values agree within the tolerance; an output that is gone (None) agrees with anything."""
    for a, b in zip(first, second):
        if a is not None and b is not None and any(abs(p - q) > tolerance for p, q in zip(a, b)):
            return False
    return True
