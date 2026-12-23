"""Merges hits at one point and rounds them into the report."""

from __future__ import annotations

import math
from typing import Dict, List

from utils.geometry.intersections.intersection_types import (
    Found,
    Hit,
    IntersectionPoint,
    IntersectionReport,
    Overlap,
    Params,
)
from utils.geometry.intersections.tolerances import (
    ABSORB_TOLERANCE,
    EPS,
    MERGE_TOLERANCE,
    SAME_POINT_ULPS,
    TWO_PI,
    round_pair,
    round_reported,
    same_point,
)


def build_report(found: Found, max_results: int, size: float) -> IntersectionReport:
    """``size`` is the smaller object's size: it, not the distance from the origin, sets which
    points are one point and how many digits tell the points apart."""
    hits = [hit for hit in _merged_hits(found.hits, size) if not _is_overlap_end(hit, found.overlaps, size)]
    points = sorted((_rounded_point(hit, size) for hit in hits), key=lambda point: (point["x"], point["y"]))
    limit = max(0, int(max_results))
    overlaps = [_rounded_overlap(overlap, size) for overlap in found.overlaps]
    return {
        "points": points[:limit],
        "overlaps": overlaps,
        "total_found": len(points),
        "truncated": len(points) > limit,
        "notes": list(found.notes),
    }


def _merged_hits(hits: List[Hit], size: float) -> List[Hit]:
    """One hit per location (a root found from both ends of a closed curve's turn).

    Hits are filed by x in slots as wide as the largest merge distance, so each is compared
    only with the hits in its own and the neighbouring slots.
    """
    merged: List[Hit] = []
    if not hits:
        return merged
    magnitude = max(max(abs(hit.x), abs(hit.y)) for hit in hits)
    width = MERGE_TOLERANCE * size + SAME_POINT_ULPS * EPS * magnitude
    slots: Dict[int, List[int]] = {}
    for hit in hits:
        slot = int(math.floor(hit.x / width)) if width > 0.0 and math.isfinite(hit.x) else 0
        nearby = sorted(i for key in (slot - 1, slot, slot + 1) for i in slots.get(key, []))
        same = [merged[i] for i in nearby if same_point((merged[i].x, merged[i].y), (hit.x, hit.y), size)]
        if same:
            same[0].tangent = same[0].tangent or hit.tangent
            for name, edges in hit.edges.items():
                kept = same[0].edges.setdefault(name, [])
                kept.extend(edge for edge in edges if edge not in kept)
            for name, vertex in hit.vertex.items():
                same[0].vertex.setdefault(name, vertex)
            continue
        # Not setdefault: Brython's dict.setdefault turns int keys into strings
        if slot in slots:
            slots[slot].append(len(merged))
        else:
            slots[slot] = [len(merged)]
        merged.append(hit)
    return merged


def _is_overlap_end(hit: Hit, overlaps: List[Overlap], size: float) -> bool:
    """A point at (or within rounding of) the end of a reported overlap is part of it."""
    ends = [overlap["start"] for overlap in overlaps if "start" in overlap]
    ends += [overlap["end"] for overlap in overlaps if "end" in overlap]
    return any(same_point((end[0], end[1]), (hit.x, hit.y), size, ABSORB_TOLERANCE) for end in ends)


def _rounded_point(hit: Hit, size: float) -> IntersectionPoint:
    x, y = round_pair((hit.x, hit.y), size)
    point: IntersectionPoint = {"x": x, "y": y}
    params = {name: _rounded_params(values) for name, values in hit.params.items() if values}
    if params:
        point["params"] = params
    if hit.edges:
        point["edges"] = {name: list(edges) for name, edges in hit.edges.items()}
    if hit.vertex:
        point["vertex"] = dict(hit.vertex)
    if hit.tangent:
        point["tangent"] = True
    return point


def _rounded_params(values: Params) -> Params:
    rounded: Params = {}
    for key, value in values.items():
        if key == "edge":
            rounded[key] = int(value)
        elif key == "angle":
            angle = round_reported(value % TWO_PI, TWO_PI)
            rounded[key] = 0.0 if angle >= round_reported(TWO_PI) else angle
        else:
            rounded[key] = round_reported(value)
    return rounded


def _rounded_overlap(overlap: Overlap, size: float) -> Overlap:
    result: Overlap = {"kind": overlap["kind"]}
    if "start" in overlap:
        result["start"] = round_pair(overlap["start"], size)
    if "end" in overlap:
        result["end"] = round_pair(overlap["end"], size)
    return result
