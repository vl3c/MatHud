"""Polygons: the hits of their edges, joined at the vertices."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from utils.geometry.intersections.curve_shapes import OpenShape, ParametricShape, Shape, is_closed, pair_size
from utils.geometry.intersections.dispatch import ordered_dispatch
from utils.geometry.intersections.intersection_types import Found, Hit
from utils.geometry.intersections.lines_and_circles import line_line
from utils.geometry.intersections.shapes import PointShape, PolygonShape
from utils.geometry.intersections.tolerances import EPS, TWO_PI, Point2, distance_between, minus, same_point

# Fractions of an edge (from a vertex) where the side of the other object is probed
# (the larger ones only when the nearer probes are lost in rounding: a tiny polygon far from
# the origin)
_PROBE_FRACTIONS = (1e-6, 1e-4, 1e-2, 0.1, 0.5)
# Angle (radians) within which a probe direction lies along a polygon's edge
_SECTOR_SLACK = 1e-9


class _PolygonHit:
    """A hit on polygon edges: the edges (index -> t) and vertex of each polygon, merged by location."""

    def __init__(self, hit: Hit) -> None:
        self.x = hit.x
        self.y = hit.y
        self.tangent = hit.tangent
        self.params = hit.params
        self.on_edges: Dict[str, Dict[int, float]] = {}
        self.at_vertex: Dict[str, int] = {}


def polygon_hits(first: Shape, second: Shape) -> Found:
    """Intersect each polygon edge with the other object (or its edges) and merge the results."""
    polygon, other = (first, second) if isinstance(first, PolygonShape) else (second, first)
    assert isinstance(polygon, PolygonShape)
    if isinstance(other, PolygonShape) and other.name < polygon.name:
        polygon, other = other, polygon
    size = pair_size(polygon, other)
    polygons = [polygon] + ([other] if isinstance(other, PolygonShape) else [])
    found = Found()
    merged: List[_PolygonHit] = []
    for i, edge in enumerate(polygon.edges):
        if edge is None:
            continue
        if isinstance(other, PolygonShape):
            for j, other_edge in enumerate(other.edges):
                if other_edge is not None:
                    edge_found = line_line(edge, other_edge)
                    _collect_edge_hits(edge_found, {polygon.name: i, other.name: j}, polygons, size, found, merged)
        else:
            _collect_edge_hits(ordered_dispatch(edge, other), {polygon.name: i}, polygons, size, found, merged)
    for record in merged:
        if record.at_vertex:
            touching = _corner_touch(record, polygon, other)
            if touching is not None:
                record.tangent = touching
        found.hits.append(_polygon_hit(record, polygons))
    return found


def _collect_edge_hits(
    edge_found: Found,
    edge_of: Dict[str, int],
    polygons: List[PolygonShape],
    size: float,
    found: Found,
    merged: List[_PolygonHit],
) -> None:
    """Add one edge pair's hits (snapped to a vertex within tolerance, merged by location) and
    overlaps; its notes (parallel edges and the like) are about single edges and are dropped."""
    found.overlaps.extend(edge_found.overlaps)
    for hit in edge_found.hits:
        record = _PolygonHit(hit)
        for shape in polygons:
            index = edge_of[shape.name]
            record.on_edges[shape.name] = {index: hit.params.get(shape.name, {}).get("t", 0.0)}
            vertex = _vertex_at(shape, index, (record.x, record.y), size)
            if vertex is not None:
                record.at_vertex[shape.name] = vertex
                if len(record.at_vertex) == 1:
                    record.x, record.y = shape.vertices[vertex]
        same = [m for m in merged if same_point((m.x, m.y), (record.x, record.y), size)]
        if not same:
            merged.append(record)
            continue
        target = same[0]
        target.tangent = target.tangent or record.tangent
        for name, edges in record.on_edges.items():
            kept = target.on_edges.setdefault(name, {})
            for index, t in edges.items():
                # Not setdefault: Brython's dict.setdefault turns int keys into strings
                if index not in kept:
                    kept[index] = t
        for name, vertex in record.at_vertex.items():
            target.at_vertex.setdefault(name, vertex)


def _vertex_at(polygon: PolygonShape, edge: int, point: Point2, size: float) -> Optional[int]:
    """The vertex at either end of ``edge`` that ``point`` is (within tolerance), if any."""
    count = len(polygon.vertices)
    for k in (edge, (edge + 1) % count):
        if same_point(polygon.vertices[k], point, size):
            return k
    return None


def _polygon_hit(record: _PolygonHit, polygons: List[PolygonShape]) -> Hit:
    """The merged hit with each polygon's edge, t, edge names and vertex."""
    polygon_names = {polygon.name for polygon in polygons}
    params = {name: values for name, values in record.params.items() if name not in polygon_names}
    hit = Hit(record.x, record.y, params, record.tangent)
    for polygon in polygons:
        vertex = record.at_vertex.get(polygon.name)
        if vertex is not None:
            outgoing = polygon.outgoing_edge(vertex)
            hit.params[polygon.name] = {"edge": outgoing, "t": 0.0}
            incoming = polygon.incoming_edge(vertex)
            hit.edges[polygon.name] = [polygon.edge_names[incoming], polygon.edge_names[outgoing]]
            hit.vertex[polygon.name] = polygon.vertex_names[vertex]
            continue
        edges = record.on_edges.get(polygon.name, {})
        if not edges:
            continue
        first = min(edges)
        hit.params[polygon.name] = {"edge": first, "t": edges[first]}
        hit.edges[polygon.name] = [polygon.edge_names[i] for i in sorted(edges)]
    return hit


def _corner_touch(record: _PolygonHit, polygon: PolygonShape, other: Shape) -> Optional[bool]:
    """At a vertex: True when the polygon's boundary stays on one side of the other object
    (touches it), False when it crosses, None when that cannot be told (an edge along it)."""
    corner = (record.x, record.y)
    vertex = record.at_vertex.get(polygon.name)
    if isinstance(other, PolygonShape):
        if vertex is None:
            # Only the other polygon has a corner here: probe this polygon's edge both ways
            return _same_sector(_local_directions(other, record, corner), _local_directions(polygon, record, corner))
        return _same_sector(_local_directions(polygon, record, corner), _local_directions(other, record, corner))
    if vertex is None:
        return None
    before, after = polygon.neighbours(vertex)
    if isinstance(other, ParametricShape):
        probes = _curve_probes(other, record, corner, (before, after))
        return None if probes is None else _same_sector((minus(before, corner), minus(after, corner)), probes)
    return _same_side(other, corner, before, after)


def _local_directions(polygon: PolygonShape, record: _PolygonHit, corner: Point2) -> Tuple[Point2, Point2]:
    """The two directions the polygon's boundary leaves ``corner`` in (along its edges)."""
    vertex = record.at_vertex.get(polygon.name)
    if vertex is not None:
        before, after = polygon.neighbours(vertex)
        return (minus(before, corner), minus(after, corner))
    edge = polygon.edges[min(record.on_edges[polygon.name])]
    assert edge is not None
    return ((edge.dx, edge.dy), (-edge.dx, -edge.dy))


def _curve_probes(
    curve: ParametricShape, record: _PolygonHit, corner: Point2, neighbours: Tuple[Point2, Point2]
) -> Optional[Tuple[Point2, Point2]]:
    """Directions from the corner to the curve a little before and after it.

    On a closed curve the probes wrap across its seam. Where an open curve ends at the
    corner, the curve is taken to run on straight (as a segment's line is), so the one probe
    there is and its opposite direction are used.
    """
    s = record.params.get(curve.name, {}).get(curve.parameter_name)
    if s is None:
        return None
    speed = math.hypot(*curve.derivative(s))
    if not math.isfinite(speed) or speed == 0.0:
        return None
    closed = is_closed(curve, (curve.t_min, curve.t_max), max(curve.extent(), EPS))
    span = curve.t_max - curve.t_min
    shortest = min(distance_between(neighbours[0], corner), distance_between(neighbours[1], corner))
    for fraction in _PROBE_FRACTIONS:
        step = fraction * shortest / speed
        directions: List[Optional[Point2]] = []
        for value in (s - step, s + step):
            if not curve.t_min <= value <= curve.t_max:
                if not closed or span <= 0.0:
                    directions.append(None)
                    continue
                value = curve.t_min + (value - curve.t_min) % span
            p = curve.point(value)
            far = all(math.isfinite(v) for v in p) and distance_between(p, corner) > 0.0
            directions.append(minus(p, corner) if far else None)
        before, after = directions
        if before is not None and after is not None:
            return (before, after)
        if before is not None or after is not None:
            known = before if before is not None else after
            assert known is not None
            if (s - step < curve.t_min) != (s + step > curve.t_max):
                # The curve ends at the corner: continue it straight
                return (known, (-known[0], -known[1]))
    return None


def _same_side(other: OpenShape, corner: Point2, before: Point2, after: Point2) -> Optional[bool]:
    """Whether points a little along both edges from the corner lie on the same side of the other object."""
    if isinstance(other, (PointShape, ParametricShape)):
        return None
    for fraction in _PROBE_FRACTIONS:
        sides = []
        for neighbour in (before, after):
            x = corner[0] + fraction * (neighbour[0] - corner[0])
            y = corner[1] + fraction * (neighbour[1] - corner[1])
            value = other.implicit(x, y)
            if not math.isfinite(value):
                return None
            if abs(value) > other.noise(x, y):
                sides.append(value > 0.0)
        if len(sides) == 2:
            return sides[0] == sides[1]
    return None


def _same_sector(rays: Tuple[Point2, Point2], probes: Tuple[Point2, Point2]) -> Optional[bool]:
    """Whether both probe directions lie in the same one of the two sectors the rays cut the
    plane into (None when a probe runs along a ray)."""
    start = math.atan2(rays[0][1], rays[0][0])
    span = (math.atan2(rays[1][1], rays[1][0]) - start) % TWO_PI

    def sector(direction: Point2) -> Optional[bool]:
        offset = (math.atan2(direction[1], direction[0]) - start) % TWO_PI
        if offset < _SECTOR_SLACK or offset > TWO_PI - _SECTOR_SLACK or abs(offset - span) < _SECTOR_SLACK:
            return None
        return offset < span

    first, second = sector(probes[0]), sector(probes[1])
    if first is None or second is None:
        return None
    return first == second
