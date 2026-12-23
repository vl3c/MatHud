"""The report of find_object_intersections and the hits it is built from."""

from __future__ import annotations

from typing import Dict, List, TypedDict

Params = Dict[str, float]


class _IntersectionPointBase(TypedDict):
    x: float
    y: float


class IntersectionPoint(_IntersectionPointBase, total=False):
    """One intersection point.

    ``params`` maps an object's name to where the point lies on it: ``t`` on a segment or
    vector (0 at its first point, 1 at its second) or a parametric curve, ``angle`` in
    radians in [0, 2*pi) on a circle or arc (polar angle about the centre) or an ellipse
    (parametric angle in the ellipse's own frame), the parameter draw_tangent_line takes.
    On a polygon the params are the ``edge`` (index of the edge from vertex ``edge`` to the
    next one) and ``t`` along it; at a vertex, the edge starting there with t = 0.
    ``edges`` maps a polygon's name to the names of the edges the point lies on (both at a
    vertex) and ``vertex`` to the vertex's name when the point is one.
    ``tangent`` marks a point where the objects touch.
    ``point_name`` is added by callers that place a point there.
    """

    params: Dict[str, Params]
    edges: Dict[str, List[str]]
    vertex: Dict[str, str]
    tangent: bool
    point_name: str


class Overlap(TypedDict, total=False):
    """A stretch shared by both objects: ``kind`` is 'line', 'segment', 'circle', 'arc',
    'ellipse' or 'curve'; ``start`` and ``end`` are its ends when it has any."""

    kind: str
    start: List[float]
    end: List[float]


class IntersectionReport(TypedDict):
    points: List[IntersectionPoint]
    overlaps: List[Overlap]
    total_found: int
    truncated: bool
    notes: List[str]


class Hit:
    """An unrounded intersection point with the objects' parameters there (and, on a polygon,
    its edges and vertex)."""

    def __init__(self, x: float, y: float, params: Dict[str, Params], tangent: bool = False) -> None:
        self.x = x
        self.y = y
        self.params = params
        self.tangent = tangent
        self.edges: Dict[str, List[str]] = {}
        self.vertex: Dict[str, str] = {}


class Found:
    """Hits, overlaps and notes collected for one pair of objects."""

    def __init__(self) -> None:
        self.hits: List[Hit] = []
        self.overlaps: List[Overlap] = []
        self.notes: List[str] = []
