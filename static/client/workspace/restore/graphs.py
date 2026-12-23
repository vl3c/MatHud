"""Rebuilds graphs and trees of a saved workspace around their restored vertices and edges."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from drawables.directed_graph import DirectedGraph
from drawables.tree import Tree
from drawables.undirected_graph import UndirectedGraph
from workspace.restore.saved_item import SavedItem, item_args, item_name

if TYPE_CHECKING:
    from view.canvas import Canvas

# An edge, its label text, whether it shows, the text the graph wrote, the write's number, and
# whether the graph created the edge.
EdgeLabelRecord = Tuple[Any, str, bool, Optional[str], Optional[int], bool]


def restore_undirected_graph(canvas: "Canvas", item: SavedItem) -> None:
    args = item_args(item)
    graph = UndirectedGraph(
        item_name(item),
        segments=_named(args.get("segments"), canvas.get_segment_by_name),
        isolated_points=_named(args.get("isolated_points"), canvas.get_point_by_name),
    )
    _add_graph(canvas, graph, graph.segments, args, canvas.get_segment_by_name)


def restore_directed_graph(canvas: "Canvas", item: SavedItem) -> None:
    args = item_args(item)
    vector_by_name = canvas.drawable_manager.vector_manager.get_vector_by_name
    graph = DirectedGraph(
        item_name(item),
        vectors=_named(args.get("vectors"), vector_by_name),
        isolated_points=_named(args.get("isolated_points"), canvas.get_point_by_name),
    )
    _add_graph(canvas, graph, graph.vectors, args, vector_by_name)


def restore_tree(canvas: "Canvas", item: SavedItem) -> None:
    args = item_args(item)
    tree = Tree(
        item_name(item),
        root=args.get("root"),
        segments=_named(args.get("segments"), canvas.get_segment_by_name),
        isolated_points=_named(args.get("isolated_points"), canvas.get_point_by_name),
    )
    _add_graph(canvas, tree, tree.segments, args, canvas.get_segment_by_name)


def _add_graph(
    canvas: "Canvas",
    graph: Any,
    edges: List[Any],
    args: Dict[str, Any],
    edge_by_name: Callable[[str], Any],
) -> None:
    """Record what the graph did not create itself, then put it on the canvas.

    Older saves do not say which points and edges existed before the graph; it then owns
    all its vertices and edges.
    """
    graph.set_preexisting(
        _named(args.get("preexisting_points"), canvas.get_point_by_name),
        _named(args.get("preexisting_edges"), edge_by_name),
        _edge_label_records(args.get("edge_label_records"), edges),
    )
    canvas.drawable_manager.drawables.add(graph)
    canvas.drawable_manager.dependency_manager.analyze_drawable_for_dependencies(graph)
    _report_missing_parts(canvas, args, edge_by_name)


def _report_missing_parts(canvas: "Canvas", args: Dict[str, Any], edge_by_name: Callable[[str], Any]) -> None:
    """Raise when the graph came back without some of its saved edges or points."""
    edges = [*(args.get("segments") or []), *(args.get("vectors") or [])]
    missing = [name for name in edges if not name or edge_by_name(name) is None]
    missing += [name for name in args.get("isolated_points") or [] if canvas.get_point_by_name(name) is None]
    if missing:
        raise ValueError(f"it came back without {', '.join(str(name) for name in missing)}")


def _named(names: Any, lookup: Callable[[str], Any]) -> List[Any]:
    """The restored drawables with these names; the graph comes back without the missing ones."""
    drawables = [lookup(name) for name in names or [] if name]
    return [drawable for drawable in drawables if drawable is not None]


def _edge_label_records(records: Any, edges: List[Any]) -> List[EdgeLabelRecord]:
    """Match saved label records to the restored graph edges by name."""
    edges_by_name = {edge.name: edge for edge in reversed(edges)}
    return [
        _edge_label_record(edges_by_name[record["edge"]], record)
        for record in records or []
        if isinstance(record, dict) and record.get("edge") in edges_by_name
    ]


def _edge_label_record(edge: Any, record: Dict[str, Any]) -> EdgeLabelRecord:
    written, seq = record.get("written"), record.get("seq")
    return (
        edge,
        str(record.get("text") or ""),
        bool(record.get("visible")),
        None if written is None else str(written),
        int(seq) if isinstance(seq, (int, float)) and not isinstance(seq, bool) else None,
        bool(record.get("created")),
    )
