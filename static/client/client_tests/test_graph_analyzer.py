from __future__ import annotations

import json
import unittest
from typing import List

from geometry.graph_state import (
    GraphEdgeDescriptor,
    GraphState,
    GraphVertexDescriptor,
    TreeState,
)
from utils.graphs.graph_analyzer import GraphAnalyzer


def _make_state(vertex_names: str, edge_specs: List[tuple], directed: bool) -> GraphState:
    """Build a GraphState from single-letter vertex names and (source, target[, weight]) tuples."""
    vertices = [GraphVertexDescriptor(v) for v in vertex_names]
    edges = [
        GraphEdgeDescriptor(
            f"e{i}", spec[0], spec[1], weight=spec[2] if len(spec) > 2 else None, name=f"{spec[0]}{spec[1]}_{i}"
        )
        for i, spec in enumerate(edge_specs)
    ]
    return GraphState("G", vertices, edges, directed=directed)


class TestAnalyzeGraphShortestPath(unittest.TestCase):
    """Tests for shortest_path operation."""

    def test_shortest_path_unweighted_simple(self) -> None:
        """Undirected graph G1: A-B, A-C, B-D, C-D, C-E, D-E, E-F. Path A to F."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C", "D", "E", "F"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B", name="AB"),
            GraphEdgeDescriptor("e2", "A", "C", name="AC"),
            GraphEdgeDescriptor("e3", "B", "D", name="BD"),
            GraphEdgeDescriptor("e4", "C", "D", name="CD"),
            GraphEdgeDescriptor("e5", "C", "E", name="CE"),
            GraphEdgeDescriptor("e6", "D", "E", name="DE"),
            GraphEdgeDescriptor("e7", "E", "F", name="EF"),
        ]
        state = GraphState("G1", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "shortest_path", {"start": "A", "goal": "F"})

        self.assertNotIn("error", result)
        path = result.get("path", [])
        self.assertEqual(path[0], "A")
        self.assertEqual(path[-1], "F")
        self.assertEqual(len(path), 4)  # A -> C -> E -> F

    def test_shortest_path_weighted_dijkstra(self) -> None:
        """Weighted graph W1: find min-cost path A to E."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C", "D", "E"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B", weight=4.0, name="AB"),
            GraphEdgeDescriptor("e2", "A", "C", weight=2.0, name="AC"),
            GraphEdgeDescriptor("e3", "B", "C", weight=1.0, name="BC"),
            GraphEdgeDescriptor("e4", "B", "D", weight=5.0, name="BD"),
            GraphEdgeDescriptor("e5", "C", "D", weight=8.0, name="CD"),
            GraphEdgeDescriptor("e6", "C", "E", weight=10.0, name="CE"),
            GraphEdgeDescriptor("e7", "D", "E", weight=2.0, name="DE"),
        ]
        state = GraphState("W1", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "shortest_path", {"start": "A", "goal": "E"})

        self.assertNotIn("error", result)
        path = result.get("path", [])
        cost = result.get("cost")
        self.assertEqual(path[0], "A")
        self.assertEqual(path[-1], "E")
        self.assertIsNotNone(cost)
        # Best path: A->C=2, C->B=1, B->D=5, D->E=2 = 10
        self.assertEqual(cost, 10.0)

    def test_shortest_path_directed(self) -> None:
        """Directed graph: A->B, A->C, B->D, C->D, D->E."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C", "D", "E"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B", name="AB"),
            GraphEdgeDescriptor("e2", "A", "C", name="AC"),
            GraphEdgeDescriptor("e3", "B", "D", name="BD"),
            GraphEdgeDescriptor("e4", "C", "D", name="CD"),
            GraphEdgeDescriptor("e5", "D", "E", name="DE"),
        ]
        state = GraphState("D1", vertices, edges, directed=True)
        result = GraphAnalyzer.analyze(state, "shortest_path", {"start": "A", "goal": "E"})

        self.assertNotIn("error", result)
        path = result.get("path", [])
        self.assertEqual(path[0], "A")
        self.assertEqual(path[-1], "E")
        self.assertEqual(len(path), 4)  # A->B->D->E or A->C->D->E

    def test_shortest_path_no_path(self) -> None:
        """No path exists between disconnected nodes."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C"]]
        edges = [GraphEdgeDescriptor("e1", "A", "B", name="AB")]
        state = GraphState("G", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "shortest_path", {"start": "A", "goal": "C"})

        self.assertIsNone(result.get("path"))

    def test_shortest_path_missing_params(self) -> None:
        """Missing start/goal returns error."""
        vertices = [GraphVertexDescriptor("A"), GraphVertexDescriptor("B")]
        edges = [GraphEdgeDescriptor("e1", "A", "B")]
        state = GraphState("G", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "shortest_path", {})

        self.assertIn("error", result)

    def test_shortest_path_highlight_vectors(self) -> None:
        """Verify highlight_vectors contains edge names along path."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B", name="seg_AB"),
            GraphEdgeDescriptor("e2", "B", "C", name="seg_BC"),
        ]
        state = GraphState("G", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "shortest_path", {"start": "A", "goal": "C"})

        highlights = result.get("highlight_vectors", [])
        self.assertEqual(len(highlights), 2)
        self.assertIn("seg_AB", highlights)
        self.assertIn("seg_BC", highlights)

    def test_shortest_path_directed_negative_weight(self) -> None:
        """Directed A->B 2, A->C 3, C->B -2: the cheapest path is A->C->B with cost 1."""
        state = _make_state("ABC", [("A", "B", 2.0), ("A", "C", 3.0), ("C", "B", -2.0)], directed=True)
        result = GraphAnalyzer.analyze(state, "shortest_path", {"start": "A", "goal": "B"})

        self.assertNotIn("error", result)
        self.assertEqual(result.get("path"), ["A", "C", "B"])
        self.assertEqual(result.get("cost"), 1.0)

    def test_shortest_path_directed_negative_cycle_reports_error(self) -> None:
        """Directed negative cycle B->C->B makes the shortest path undefined."""
        state = _make_state("ABC", [("A", "B", 1.0), ("B", "C", -3.0), ("C", "B", 1.0)], directed=True)
        result = GraphAnalyzer.analyze(state, "shortest_path", {"start": "A", "goal": "C"})

        self.assertIn("error", result)
        self.assertIn("negative cycle", result["error"])

    def test_shortest_path_undirected_negative_weight_reports_error(self) -> None:
        """Undirected negative edge is a negative cycle; must error instead of looping forever."""
        state = _make_state("ABC", [("A", "B", -1.0), ("B", "C", 5.0)], directed=False)
        result = GraphAnalyzer.analyze(state, "shortest_path", {"start": "A", "goal": "C"})

        self.assertIn("error", result)
        self.assertIn("negative", result["error"])

    def test_shortest_path_parallel_edges_use_minimum_weight(self) -> None:
        """Parallel edges A-B (1) and A-B (5): the cheaper edge determines the cost."""
        for directed in (False, True):
            state = _make_state("AB", [("A", "B", 1.0), ("A", "B", 5.0)], directed=directed)
            result = GraphAnalyzer.analyze(state, "shortest_path", {"start": "A", "goal": "B"})

            self.assertEqual(result.get("cost"), 1.0)
            self.assertEqual(result.get("highlight_vectors"), ["AB_0"])

    def test_shortest_path_highlights_the_cheaper_parallel_edge(self) -> None:
        """Parallel A-B (5) then A-B (1): the highlighted edge is the one the path uses."""
        state = _make_state("AB", [("A", "B", 5.0), ("B", "A", 1.0)], directed=False)
        result = GraphAnalyzer.analyze(state, "shortest_path", {"start": "A", "goal": "B"})

        self.assertEqual(result.get("cost"), 1.0)
        self.assertEqual(result.get("highlight_vectors"), ["BA_1"])


class TestAnalyzeGraphMST(unittest.TestCase):
    """Tests for minimum spanning tree (mst) operation."""

    def test_mst_weighted_graph(self) -> None:
        """MST on weighted graph W1."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C", "D", "E"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B", weight=4.0, name="AB"),
            GraphEdgeDescriptor("e2", "A", "C", weight=2.0, name="AC"),
            GraphEdgeDescriptor("e3", "B", "C", weight=1.0, name="BC"),
            GraphEdgeDescriptor("e4", "B", "D", weight=5.0, name="BD"),
            GraphEdgeDescriptor("e5", "C", "D", weight=8.0, name="CD"),
            GraphEdgeDescriptor("e6", "C", "E", weight=10.0, name="CE"),
            GraphEdgeDescriptor("e7", "D", "E", weight=2.0, name="DE"),
        ]
        state = GraphState("W1", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "mst", {})

        self.assertNotIn("error", result)
        mst_edges = result.get("edges", [])
        self.assertEqual(len(mst_edges), 4)  # n-1 edges for 5 vertices
        highlights = result.get("highlight_vectors", [])
        self.assertEqual(len(highlights), 4)

    def test_mst_unweighted_graph(self) -> None:
        """MST on unweighted graph treats all edges as weight 1."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C", "D"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B", name="AB"),
            GraphEdgeDescriptor("e2", "B", "C", name="BC"),
            GraphEdgeDescriptor("e3", "C", "D", name="CD"),
            GraphEdgeDescriptor("e4", "A", "D", name="AD"),
        ]
        state = GraphState("G", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "mst", {})

        mst_edges = result.get("edges", [])
        self.assertEqual(len(mst_edges), 3)
        self.assertTrue(result.get("connected"))

    def test_mst_isolated_vertex_flags_disconnected(self) -> None:
        """Isolated vertex D is not spanned; result is a forest flagged as disconnected."""
        state = _make_state("ABCD", [("A", "B", 1.0), ("B", "C", 2.0)], directed=False)
        result = GraphAnalyzer.analyze(state, "mst", {})

        self.assertEqual(len(result.get("edges", [])), 2)
        self.assertFalse(result.get("connected"))
        self.assertIn("note", result)

    def test_mst_two_components_returns_forest(self) -> None:
        """Two components A-B and C-D yield a minimum spanning forest, not an empty result."""
        state = _make_state("ABCD", [("A", "B", 1.0), ("C", "D", 2.0)], directed=False)
        result = GraphAnalyzer.analyze(state, "mst", {})

        edges = {frozenset(e) for e in result.get("edges", [])}
        self.assertEqual(edges, {frozenset({"A", "B"}), frozenset({"C", "D"})})
        self.assertEqual(len(result.get("highlight_vectors", [])), 2)
        self.assertFalse(result.get("connected"))
        self.assertIn("note", result)

    def test_mst_parallel_edges_use_minimum_weight(self) -> None:
        """Parallel B-A (5) and A-B (1): the cheap A-B edge belongs to the MST."""
        state = _make_state("ABC", [("B", "A", 5.0), ("A", "B", 1.0), ("A", "C", 2.0), ("C", "B", 2.0)], directed=False)
        result = GraphAnalyzer.analyze(state, "mst", {})

        edges = {frozenset(e) for e in result.get("edges", [])}
        self.assertEqual(len(edges), 2)
        self.assertIn(frozenset({"A", "B"}), edges)
        self.assertIn("AB_1", result.get("highlight_vectors", []))
        self.assertNotIn("BA_0", result.get("highlight_vectors", []))

    def test_mst_edges_are_json_lists(self) -> None:
        """MST edges are [source, target] lists, so the raw result serializes as JSON."""
        state = _make_state("ABCD", [("A", "B", 1.0), ("B", "C", 2.0), ("A", "C", 4.0), ("C", "D", 1.0)], False)
        result = GraphAnalyzer.analyze(state, "mst", {})

        edges = result.get("edges", [])
        self.assertEqual(len(edges), 3)
        for edge in edges:
            self.assertIsInstance(edge, list)
        self.assertEqual({frozenset(edge) for edge in edges}, {frozenset("AB"), frozenset("BC"), frozenset("CD")})
        self.assertEqual(json.loads(json.dumps(result))["edges"], edges)


class TestAnalyzeGraphTopologicalSort(unittest.TestCase):
    """Tests for topological_sort operation."""

    def test_topological_sort_dag(self) -> None:
        """DAG: A->C, B->C, C->D, C->E, D->F, E->F."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C", "D", "E", "F"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "C"),
            GraphEdgeDescriptor("e2", "B", "C"),
            GraphEdgeDescriptor("e3", "C", "D"),
            GraphEdgeDescriptor("e4", "C", "E"),
            GraphEdgeDescriptor("e5", "D", "F"),
            GraphEdgeDescriptor("e6", "E", "F"),
        ]
        state = GraphState("DAG1", vertices, edges, directed=True, graph_type="dag")
        result = GraphAnalyzer.analyze(state, "topological_sort", {})

        self.assertNotIn("error", result)
        order = result.get("order", [])
        self.assertEqual(len(order), 6)
        # A and B must come before C; C before D,E; D,E before F
        self.assertLess(order.index("A"), order.index("C"))
        self.assertLess(order.index("B"), order.index("C"))
        self.assertLess(order.index("C"), order.index("D"))
        self.assertLess(order.index("C"), order.index("E"))
        self.assertLess(order.index("D"), order.index("F"))
        self.assertLess(order.index("E"), order.index("F"))

    def test_topological_sort_linear_chain(self) -> None:
        """Linear DAG: A->B->C->D."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C", "D"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B"),
            GraphEdgeDescriptor("e2", "B", "C"),
            GraphEdgeDescriptor("e3", "C", "D"),
        ]
        state = GraphState("Chain", vertices, edges, directed=True, graph_type="dag")
        result = GraphAnalyzer.analyze(state, "topological_sort", {})

        order = result.get("order", [])
        self.assertEqual(order, ["A", "B", "C", "D"])

    def test_topological_sort_includes_isolated_vertex(self) -> None:
        """Isolated vertex D must appear in the topological order."""
        state = _make_state("ABCD", [("A", "B"), ("B", "C")], directed=True)
        result = GraphAnalyzer.analyze(state, "topological_sort", {})

        order = result.get("order") or []
        self.assertEqual(sorted(order), ["A", "B", "C", "D"])
        self.assertLess(order.index("A"), order.index("B"))
        self.assertLess(order.index("B"), order.index("C"))


class TestAnalyzeGraphBridges(unittest.TestCase):
    """Tests for bridges operation."""

    def test_bridges_simple_chain(self) -> None:
        """Chain graph A-B-C-D has all edges as bridges."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C", "D"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B", name="AB"),
            GraphEdgeDescriptor("e2", "B", "C", name="BC"),
            GraphEdgeDescriptor("e3", "C", "D", name="CD"),
        ]
        state = GraphState("Chain", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "bridges", {})

        bridges = result.get("bridges", [])
        self.assertEqual(len(bridges), 3)
        highlights = result.get("highlight_vectors", [])
        self.assertEqual(len(highlights), 3)

    def test_bridges_cycle_no_bridges(self) -> None:
        """Cycle A-B-C-D-A has no bridges."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C", "D"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B", name="AB"),
            GraphEdgeDescriptor("e2", "B", "C", name="BC"),
            GraphEdgeDescriptor("e3", "C", "D", name="CD"),
            GraphEdgeDescriptor("e4", "D", "A", name="DA"),
        ]
        state = GraphState("Cycle", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "bridges", {})

        bridges = result.get("bridges", [])
        self.assertEqual(len(bridges), 0)

    def test_bridges_mixed(self) -> None:
        """Graph with one bridge: cycle A-B-C-A plus D connected only to C."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C", "D"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B", name="AB"),
            GraphEdgeDescriptor("e2", "B", "C", name="BC"),
            GraphEdgeDescriptor("e3", "C", "A", name="CA"),
            GraphEdgeDescriptor("e4", "C", "D", name="CD"),
        ]
        state = GraphState("Mixed", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "bridges", {})

        bridges = result.get("bridges", [])
        self.assertEqual(len(bridges), 1)
        bridge_vertices = bridges[0]
        self.assertIn("C", bridge_vertices)
        self.assertIn("D", bridge_vertices)

    def test_bridges_directed_uses_underlying_undirected_graph(self) -> None:
        """Directed triangle A->B, C->B, A->C has no bridges in its underlying graph."""
        state = _make_state("ABC", [("A", "B"), ("C", "B"), ("A", "C")], directed=True)
        result = GraphAnalyzer.analyze(state, "bridges", {})

        self.assertEqual(result.get("bridges"), [])
        self.assertEqual(result.get("highlight_vectors"), [])

    def test_bridges_are_json_lists(self) -> None:
        """Bridges are [u, v] lists, so the raw result serializes as JSON."""
        state = _make_state("ABCD", [("A", "B"), ("B", "C"), ("C", "A"), ("C", "D")], directed=False)
        result = GraphAnalyzer.analyze(state, "bridges", {})

        bridges = result.get("bridges", [])
        self.assertEqual(len(bridges), 1)
        self.assertIsInstance(bridges[0], list)
        self.assertEqual(sorted(bridges[0]), ["C", "D"])
        self.assertEqual(json.loads(json.dumps(result))["bridges"], bridges)

    def test_bridges_parallel_edges_are_not_bridges(self) -> None:
        """A doubled edge A-B keeps A and B connected without either copy; B-C is still a bridge."""
        state = _make_state("ABC", [("A", "B"), ("B", "A"), ("B", "C")], directed=False)
        result = GraphAnalyzer.analyze(state, "bridges", {})

        self.assertEqual([sorted(b) for b in result.get("bridges", [])], [["B", "C"]])
        self.assertEqual(result.get("highlight_vectors"), ["BC_2"])

    def test_bridges_directed_two_way_edge_is_not_a_bridge(self) -> None:
        """A->B and B->A are two parallel edges of the underlying undirected graph."""
        state = _make_state("ABC", [("A", "B"), ("B", "A"), ("B", "C")], directed=True)
        result = GraphAnalyzer.analyze(state, "bridges", {})

        self.assertEqual([sorted(b) for b in result.get("bridges", [])], [["B", "C"]])


class TestAnalyzeGraphArticulationPoints(unittest.TestCase):
    """Tests for articulation_points operation."""

    def test_articulation_points_chain(self) -> None:
        """Chain A-B-C-D: B and C are articulation points."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C", "D"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B"),
            GraphEdgeDescriptor("e2", "B", "C"),
            GraphEdgeDescriptor("e3", "C", "D"),
        ]
        state = GraphState("Chain", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "articulation_points", {})

        points = result.get("articulation_points", [])
        self.assertIn("B", points)
        self.assertIn("C", points)
        self.assertEqual(len(points), 2)

    def test_articulation_points_cycle(self) -> None:
        """Cycle has no articulation points."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C", "D"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B"),
            GraphEdgeDescriptor("e2", "B", "C"),
            GraphEdgeDescriptor("e3", "C", "D"),
            GraphEdgeDescriptor("e4", "D", "A"),
        ]
        state = GraphState("Cycle", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "articulation_points", {})

        points = result.get("articulation_points", [])
        self.assertEqual(len(points), 0)

    def test_articulation_points_directed_uses_underlying_undirected_graph(self) -> None:
        """Directed A->B, C->B: removing B disconnects A from C, so B is an articulation point."""
        state = _make_state("ABC", [("A", "B"), ("C", "B")], directed=True)
        result = GraphAnalyzer.analyze(state, "articulation_points", {})

        self.assertEqual(result.get("articulation_points"), ["B"])


class TestAnalyzeGraphEulerStatus(unittest.TestCase):
    """Tests for euler_status operation."""

    def test_euler_status_eulerian_cycle(self) -> None:
        """Even-degree cycle has Euler cycle."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C", "D"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B"),
            GraphEdgeDescriptor("e2", "B", "C"),
            GraphEdgeDescriptor("e3", "C", "D"),
            GraphEdgeDescriptor("e4", "D", "A"),
        ]
        state = GraphState("Cycle4", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "euler_status", {})

        status = result.get("status")
        self.assertEqual(status, "cycle")

    def test_euler_status_semi_eulerian(self) -> None:
        """Chain A-B-C has exactly two odd-degree vertices, so has Euler path."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B"),
            GraphEdgeDescriptor("e2", "B", "C"),
        ]
        state = GraphState("Chain", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "euler_status", {})

        status = result.get("status")
        self.assertEqual(status, "path")

    def test_euler_status_not_eulerian(self) -> None:
        """Star graph with 4 leaves: center has degree 4, leaves have degree 1 (4 odd vertices)."""
        vertices = [GraphVertexDescriptor(v) for v in ["C", "A", "B", "D", "E"]]
        edges = [
            GraphEdgeDescriptor("e1", "C", "A"),
            GraphEdgeDescriptor("e2", "C", "B"),
            GraphEdgeDescriptor("e3", "C", "D"),
            GraphEdgeDescriptor("e4", "C", "E"),
        ]
        state = GraphState("Star", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "euler_status", {})

        status = result.get("status")
        self.assertIsNone(status)  # More than 2 odd-degree vertices

    def test_euler_status_ignores_isolated_vertex(self) -> None:
        """Triangle plus isolated D still has an Euler cycle over its edges."""
        state = _make_state("ABCD", [("A", "B"), ("B", "C"), ("C", "A")], directed=False)
        result = GraphAnalyzer.analyze(state, "euler_status", {})

        self.assertEqual(result.get("status"), "cycle")

    def test_euler_status_directed_cycle(self) -> None:
        """Directed cycle A->B->C->A is balanced, so it has an Euler circuit."""
        state = _make_state("ABC", [("A", "B"), ("B", "C"), ("C", "A")], directed=True)
        result = GraphAnalyzer.analyze(state, "euler_status", {})

        self.assertEqual(result.get("status"), "cycle")

    def test_euler_status_directed_path(self) -> None:
        """Directed A->B->C has one +1 and one -1 vertex, so it has an Euler path."""
        state = _make_state("ABC", [("A", "B"), ("B", "C")], directed=True)
        result = GraphAnalyzer.analyze(state, "euler_status", {})

        self.assertEqual(result.get("status"), "path")

    def test_euler_status_directed_fan_out_not_eulerian(self) -> None:
        """Directed A->B, A->C: A has out-degree 2, no Euler path or circuit."""
        state = _make_state("ABC", [("A", "B"), ("A", "C")], directed=True)
        result = GraphAnalyzer.analyze(state, "euler_status", {})

        self.assertIsNone(result.get("status"))

    def test_euler_status_counts_parallel_edges(self) -> None:
        """A doubled edge A-B gives A and B degree 2: an Euler circuit, not a path."""
        state = _make_state("AB", [("A", "B"), ("A", "B")], directed=False)
        self.assertEqual(GraphAnalyzer.analyze(state, "euler_status", {}).get("status"), "cycle")

        state = _make_state("ABC", [("A", "B"), ("A", "B"), ("B", "C")], directed=False)
        self.assertEqual(GraphAnalyzer.analyze(state, "euler_status", {}).get("status"), "path")

    def test_euler_status_counts_a_loop_twice(self) -> None:
        """A loop at A adds 2 to A's degree: A-A plus A-B leaves A and B odd, an Euler path."""
        state = _make_state("AB", [("A", "A"), ("A", "B")], directed=False)
        self.assertEqual(GraphAnalyzer.analyze(state, "euler_status", {}).get("status"), "path")


class TestAnalyzeGraphBipartite(unittest.TestCase):
    """Tests for bipartite operation."""

    def test_bipartite_true_even_cycle(self) -> None:
        """Even cycle is bipartite."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C", "D"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B"),
            GraphEdgeDescriptor("e2", "B", "C"),
            GraphEdgeDescriptor("e3", "C", "D"),
            GraphEdgeDescriptor("e4", "D", "A"),
        ]
        state = GraphState("C4", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "bipartite", {})

        self.assertTrue(result.get("is_bipartite"))
        coloring = result.get("coloring", {})
        self.assertEqual(len(coloring), 4)

    def test_bipartite_false_odd_cycle(self) -> None:
        """Odd cycle (triangle) is not bipartite."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B"),
            GraphEdgeDescriptor("e2", "B", "C"),
            GraphEdgeDescriptor("e3", "C", "A"),
        ]
        state = GraphState("K3", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "bipartite", {})

        self.assertFalse(result.get("is_bipartite"))

    def test_bipartite_complete_bipartite_k23(self) -> None:
        """K_{2,3} is bipartite: partition {A,B} and {C,D,E}."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C", "D", "E"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "C"),
            GraphEdgeDescriptor("e2", "A", "D"),
            GraphEdgeDescriptor("e3", "A", "E"),
            GraphEdgeDescriptor("e4", "B", "C"),
            GraphEdgeDescriptor("e5", "B", "D"),
            GraphEdgeDescriptor("e6", "B", "E"),
        ]
        state = GraphState("K23", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "bipartite", {})

        self.assertTrue(result.get("is_bipartite"))
        coloring = result.get("coloring", {})
        # A and B should have same color; C, D, E should have the other
        self.assertEqual(coloring["A"], coloring["B"])
        self.assertEqual(coloring["C"], coloring["D"])
        self.assertEqual(coloring["D"], coloring["E"])
        self.assertNotEqual(coloring["A"], coloring["C"])

    def test_bipartite_directed_uses_underlying_undirected_graph(self) -> None:
        """Directed A->B, C->D, B->D: the underlying graph is a path, hence bipartite."""
        state = _make_state("ABCD", [("A", "B"), ("C", "D"), ("B", "D")], directed=True)
        result = GraphAnalyzer.analyze(state, "bipartite", {})

        self.assertTrue(result.get("is_bipartite"))
        coloring = result.get("coloring", {})
        self.assertNotEqual(coloring["A"], coloring["B"])
        self.assertNotEqual(coloring["B"], coloring["D"])
        self.assertNotEqual(coloring["C"], coloring["D"])


class TestAnalyzeGraphBFSDFS(unittest.TestCase):
    """Tests for bfs and dfs operations."""

    def test_bfs_order(self) -> None:
        """BFS from A in graph A-B, A-C, B-D, C-D."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C", "D"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B"),
            GraphEdgeDescriptor("e2", "A", "C"),
            GraphEdgeDescriptor("e3", "B", "D"),
            GraphEdgeDescriptor("e4", "C", "D"),
        ]
        state = GraphState("G", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "bfs", {"start": "A"})

        order = result.get("order", [])
        self.assertEqual(order[0], "A")
        self.assertIn("B", order[1:3])
        self.assertIn("C", order[1:3])
        self.assertEqual(order[-1], "D")

    def test_dfs_order(self) -> None:
        """DFS from A in graph A-B, A-C, B-D."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C", "D"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B"),
            GraphEdgeDescriptor("e2", "A", "C"),
            GraphEdgeDescriptor("e3", "B", "D"),
        ]
        state = GraphState("G", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "dfs", {"start": "A"})

        order = result.get("order", [])
        self.assertEqual(order[0], "A")
        self.assertEqual(len(order), 4)

    def test_bfs_missing_start(self) -> None:
        """BFS without start returns None order."""
        vertices = [GraphVertexDescriptor("A")]
        state = GraphState("G", vertices, [], directed=False)
        result = GraphAnalyzer.analyze(state, "bfs", {})

        self.assertIsNone(result.get("order"))

    def test_bfs_dfs_from_isolated_vertex(self) -> None:
        """BFS/DFS starting at an isolated vertex visit just that vertex."""
        state = _make_state("ABD", [("A", "B")], directed=False)

        self.assertEqual(GraphAnalyzer.analyze(state, "bfs", {"start": "D"}).get("order"), ["D"])
        self.assertEqual(GraphAnalyzer.analyze(state, "dfs", {"start": "D"}).get("order"), ["D"])


class TestAnalyzeGraphTreeOperations(unittest.TestCase):
    """Tests for tree-specific operations: levels, diameter, lca."""

    def _make_tree_state(self, name: str, vertex_names: List[str], edge_pairs: List[tuple], root: str) -> TreeState:
        vertices = [GraphVertexDescriptor(v) for v in vertex_names]
        edges = [GraphEdgeDescriptor(f"e{i}", src, tgt, name=f"{src}{tgt}") for i, (src, tgt) in enumerate(edge_pairs)]
        return TreeState(name, vertices, edges, root=root)

    def test_levels_simple_tree(self) -> None:
        """Tree T1 rooted at A: A-B, A-C, B-D, B-E, C-F, C-G."""
        state = self._make_tree_state(
            "T1",
            ["A", "B", "C", "D", "E", "F", "G"],
            [("A", "B"), ("A", "C"), ("B", "D"), ("B", "E"), ("C", "F"), ("C", "G")],
            root="A",
        )
        result = GraphAnalyzer.analyze(state, "levels", {"root": "A"})

        levels = result.get("levels", [])
        self.assertEqual(levels[0], ["A"])
        self.assertEqual(set(levels[1]), {"B", "C"})
        self.assertEqual(set(levels[2]), {"D", "E", "F", "G"})

    def test_diameter_linear_tree(self) -> None:
        """Linear tree A-B-C-D-E has diameter path of length 4 (5 nodes)."""
        state = self._make_tree_state(
            "Linear",
            ["A", "B", "C", "D", "E"],
            [("A", "B"), ("B", "C"), ("C", "D"), ("D", "E")],
            root="C",
        )
        result = GraphAnalyzer.analyze(state, "diameter", {})

        path = result.get("path", [])
        self.assertEqual(len(path), 5)
        self.assertIn("A", path)
        self.assertIn("E", path)

    def test_diameter_star_tree(self) -> None:
        """Star tree with center C and leaves A,B,D,E has diameter 2 (3 nodes)."""
        state = self._make_tree_state(
            "Star",
            ["C", "A", "B", "D", "E"],
            [("C", "A"), ("C", "B"), ("C", "D"), ("C", "E")],
            root="C",
        )
        result = GraphAnalyzer.analyze(state, "diameter", {})

        path = result.get("path", [])
        self.assertEqual(len(path), 3)  # leaf - center - leaf

    def test_lca_sibling_nodes(self) -> None:
        """LCA of siblings D and E in tree rooted at A with A-B, B-D, B-E is B."""
        state = self._make_tree_state(
            "T",
            ["A", "B", "D", "E"],
            [("A", "B"), ("B", "D"), ("B", "E")],
            root="A",
        )
        result = GraphAnalyzer.analyze(state, "lca", {"root": "A", "a": "D", "b": "E"})

        self.assertEqual(result.get("lca"), "B")

    def test_lca_ancestor_descendant(self) -> None:
        """LCA of A and D where D is descendant of A via B is A itself."""
        state = self._make_tree_state(
            "T",
            ["A", "B", "D"],
            [("A", "B"), ("B", "D")],
            root="A",
        )
        result = GraphAnalyzer.analyze(state, "lca", {"root": "A", "a": "A", "b": "D"})

        self.assertEqual(result.get("lca"), "A")

    def test_lca_cousins(self) -> None:
        """LCA of cousins E and G in tree A-B, A-C, B-D, B-E, C-F, C-G is A."""
        state = self._make_tree_state(
            "T1",
            ["A", "B", "C", "D", "E", "F", "G"],
            [("A", "B"), ("A", "C"), ("B", "D"), ("B", "E"), ("C", "F"), ("C", "G")],
            root="A",
        )
        result = GraphAnalyzer.analyze(state, "lca", {"root": "A", "a": "E", "b": "G"})

        self.assertEqual(result.get("lca"), "A")

    def test_lca_missing_params(self) -> None:
        """LCA without a and b returns error."""
        state = self._make_tree_state("T", ["A", "B"], [("A", "B")], root="A")
        result = GraphAnalyzer.analyze(state, "lca", {"root": "A"})

        self.assertIn("error", result)


class TestAnalyzeGraphTreeTransforms(unittest.TestCase):
    """Tests for tree transform operations: reroot, balance_children, invert_children."""

    def _make_tree_state(self, name: str, vertex_names: List[str], edge_pairs: List[tuple], root: str) -> TreeState:
        vertices = [GraphVertexDescriptor(v) for v in vertex_names]
        edges = [GraphEdgeDescriptor(f"e{i}", src, tgt) for i, (src, tgt) in enumerate(edge_pairs)]
        return TreeState(name, vertices, edges, root=root)

    def test_reroot_simple(self) -> None:
        """Reroot tree A-B-C from A to B."""
        state = self._make_tree_state("T", ["A", "B", "C"], [("A", "B"), ("B", "C")], root="A")
        result = GraphAnalyzer.analyze(state, "reroot", {"root": "A", "new_root": "B"})

        self.assertNotIn("error", result)
        parent = result.get("parent", {})
        self.assertIsNone(parent.get("B"))  # B is new root
        self.assertEqual(parent.get("A"), "B")
        self.assertEqual(parent.get("C"), "B")

    def test_reroot_to_leaf(self) -> None:
        """Reroot tree A-B, A-C from A to C."""
        state = self._make_tree_state("T", ["A", "B", "C"], [("A", "B"), ("A", "C")], root="A")
        result = GraphAnalyzer.analyze(state, "reroot", {"root": "A", "new_root": "C"})

        parent = result.get("parent", {})
        self.assertIsNone(parent.get("C"))
        self.assertEqual(parent.get("A"), "C")
        self.assertEqual(parent.get("B"), "A")

    def test_reroot_missing_new_root(self) -> None:
        """Reroot without new_root returns error."""
        state = self._make_tree_state("T", ["A", "B"], [("A", "B")], root="A")
        result = GraphAnalyzer.analyze(state, "reroot", {"root": "A"})

        self.assertIn("error", result)

    def test_balance_children(self) -> None:
        """Balance children sorts by subtree size."""
        state = self._make_tree_state(
            "T",
            ["A", "B", "C", "D", "E"],
            [("A", "B"), ("A", "C"), ("B", "D"), ("B", "E")],
            root="A",
        )
        result = GraphAnalyzer.analyze(state, "balance_children", {"root": "A"})

        self.assertNotIn("error", result)
        children = result.get("children", {})
        self.assertIn("A", children)
        # B has 2 descendants, C has 0, so B should come after C in balanced order
        a_children = children.get("A", [])
        self.assertEqual(len(a_children), 2)

    def test_invert_children(self) -> None:
        """Invert children reverses child order."""
        state = self._make_tree_state(
            "T",
            ["A", "B", "C", "D"],
            [("A", "B"), ("A", "C"), ("A", "D")],
            root="A",
        )
        result = GraphAnalyzer.analyze(state, "invert_children", {"root": "A"})

        self.assertNotIn("error", result)
        children = result.get("children", {})
        a_children = children.get("A", [])
        self.assertEqual(len(a_children), 3)


class TestAnalyzeGraphEdgeCases(unittest.TestCase):
    """Edge case and error handling tests."""

    def test_unsupported_operation(self) -> None:
        """Unknown operation returns error."""
        vertices = [GraphVertexDescriptor("A")]
        state = GraphState("G", vertices, [], directed=False)
        result = GraphAnalyzer.analyze(state, "unknown_op", {})

        self.assertIn("error", result)

    def test_resolve_root_old_format(self) -> None:
        """Test that _resolve_root handles old internal ID format like 'v0'."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B"),
            GraphEdgeDescriptor("e2", "A", "C"),
        ]
        # Simulate old format: root is "v0" but adjacency uses point names
        state = TreeState("T", vertices, edges, root="v0")

        resolved = GraphAnalyzer._resolve_root(state, {})
        self.assertEqual(resolved, "A")

    def test_resolve_root_already_valid(self) -> None:
        """Test that _resolve_root returns root as-is if it is a vertex."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C"]]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B"),
            GraphEdgeDescriptor("e2", "A", "C"),
        ]
        state = TreeState("T", vertices, edges, root="A")

        resolved = GraphAnalyzer._resolve_root(state, {})
        self.assertEqual(resolved, "A")

    def test_resolve_root_from_params(self) -> None:
        """Test that _resolve_root prefers params over state.root."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C"]]
        edges = [GraphEdgeDescriptor("e1", "A", "B")]
        state = TreeState("T", vertices, edges, root="A")

        resolved = GraphAnalyzer._resolve_root(state, {"root": "B"})
        self.assertEqual(resolved, "B")

    def test_resolve_root_unknown_is_an_error(self) -> None:
        """An unknown root is an error listing the vertices, not a silent fallback."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B"]]
        state = TreeState("T", vertices, [GraphEdgeDescriptor("e1", "A", "B")], root="A")

        resolved = GraphAnalyzer._resolve_root(state, {"root": "Z"})
        self.assertIsInstance(resolved, dict)
        self.assertIn("A, B", resolved["error"])

    def test_empty_graph(self) -> None:
        """Operations on empty graph don't crash."""
        state = GraphState("Empty", [], [], directed=False)

        result = GraphAnalyzer.analyze(state, "bfs", {"start": "X"})
        self.assertIsNone(result.get("order"))

        result = GraphAnalyzer.analyze(state, "bridges", {})
        self.assertEqual(result.get("bridges", []), [])

    def test_single_vertex(self) -> None:
        """Single vertex graph operations."""
        vertices = [GraphVertexDescriptor("A")]
        state = GraphState("Single", vertices, [], directed=False)

        # BFS on single vertex with no edges visits just that vertex
        result = GraphAnalyzer.analyze(state, "bfs", {"start": "A"})
        self.assertEqual(result.get("order"), ["A"])

        # Euler status on empty graph: connected (trivially) with 0 odd-degree vertices
        result = GraphAnalyzer.analyze(state, "euler_status", {})
        self.assertEqual(result.get("status"), "cycle")


class TestAnalyzeGraphCompleteGraph(unittest.TestCase):
    """Tests using complete graphs (Kn)."""

    def test_k4_bridges(self) -> None:
        """K4 has no bridges."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C", "D"]]
        edges = [
            GraphEdgeDescriptor(f"e{i}", src, tgt)
            for i, (src, tgt) in enumerate(
                [
                    ("A", "B"),
                    ("A", "C"),
                    ("A", "D"),
                    ("B", "C"),
                    ("B", "D"),
                    ("C", "D"),
                ]
            )
        ]
        state = GraphState("K4", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "bridges", {})

        self.assertEqual(len(result.get("bridges", [])), 0)

    def test_k4_not_bipartite(self) -> None:
        """K4 is not bipartite (contains K3)."""
        vertices = [GraphVertexDescriptor(v) for v in ["A", "B", "C", "D"]]
        edges = [
            GraphEdgeDescriptor(f"e{i}", src, tgt)
            for i, (src, tgt) in enumerate(
                [
                    ("A", "B"),
                    ("A", "C"),
                    ("A", "D"),
                    ("B", "C"),
                    ("B", "D"),
                    ("C", "D"),
                ]
            )
        ]
        state = GraphState("K4", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "bipartite", {})

        self.assertFalse(result.get("is_bipartite"))


class TestAnalyzeGraphGridGraph(unittest.TestCase):
    """Tests on grid-structured graphs."""

    def test_grid_2x2_bipartite(self) -> None:
        """2x2 grid is bipartite."""
        vertices = [GraphVertexDescriptor(v) for v in ["r1c1", "r1c2", "r2c1", "r2c2"]]
        edges = [
            GraphEdgeDescriptor("e1", "r1c1", "r1c2"),
            GraphEdgeDescriptor("e2", "r1c1", "r2c1"),
            GraphEdgeDescriptor("e3", "r1c2", "r2c2"),
            GraphEdgeDescriptor("e4", "r2c1", "r2c2"),
        ]
        state = GraphState("Grid2x2", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "bipartite", {})

        self.assertTrue(result.get("is_bipartite"))

    def test_grid_shortest_path(self) -> None:
        """Shortest path across 2x2 grid corners."""
        vertices = [GraphVertexDescriptor(v) for v in ["r1c1", "r1c2", "r2c1", "r2c2"]]
        edges = [
            GraphEdgeDescriptor("e1", "r1c1", "r1c2", name="e1"),
            GraphEdgeDescriptor("e2", "r1c1", "r2c1", name="e2"),
            GraphEdgeDescriptor("e3", "r1c2", "r2c2", name="e3"),
            GraphEdgeDescriptor("e4", "r2c1", "r2c2", name="e4"),
        ]
        state = GraphState("Grid2x2", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "shortest_path", {"start": "r1c1", "goal": "r2c2"})

        path = result.get("path", [])
        self.assertEqual(path[0], "r1c1")
        self.assertEqual(path[-1], "r2c2")
        self.assertEqual(len(path), 3)  # Corner to corner in 2 steps


class TestAnalyzeGraphConvexHull(unittest.TestCase):
    """Tests for convex_hull operation in analyze_graph."""

    def test_convex_hull_triangle_graph(self) -> None:
        """3 vertices forming triangle, hull = all 3."""
        vertices = [
            GraphVertexDescriptor("A", x=0.0, y=0.0),
            GraphVertexDescriptor("B", x=2.0, y=0.0),
            GraphVertexDescriptor("C", x=1.0, y=2.0),
        ]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B"),
            GraphEdgeDescriptor("e2", "B", "C"),
            GraphEdgeDescriptor("e3", "C", "A"),
        ]
        state = GraphState("Triangle", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "convex_hull", {})

        self.assertNotIn("error", result)
        hull = result.get("hull", [])
        hull_vertices = result.get("hull_vertices", [])
        self.assertEqual(len(hull), 3)
        self.assertEqual(len(hull_vertices), 3)
        self.assertEqual(set(hull_vertices), {"A", "B", "C"})

    def test_convex_hull_with_interior_vertex(self) -> None:
        """4 vertices, 1 inside, hull = 3 outer."""
        vertices = [
            GraphVertexDescriptor("A", x=0.0, y=0.0),
            GraphVertexDescriptor("B", x=2.0, y=0.0),
            GraphVertexDescriptor("C", x=1.0, y=2.0),
            GraphVertexDescriptor("D", x=1.0, y=0.5),  # interior point
        ]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B"),
            GraphEdgeDescriptor("e2", "B", "C"),
            GraphEdgeDescriptor("e3", "C", "A"),
            GraphEdgeDescriptor("e4", "A", "D"),
        ]
        state = GraphState("TriangleWithCenter", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "convex_hull", {})

        hull_vertices = result.get("hull_vertices", [])
        self.assertEqual(len(hull_vertices), 3)
        self.assertNotIn("D", hull_vertices)

    def test_convex_hull_collinear_vertices(self) -> None:
        """Line of vertices, hull = 2 endpoints."""
        vertices = [
            GraphVertexDescriptor("A", x=0.0, y=0.0),
            GraphVertexDescriptor("B", x=1.0, y=0.0),
            GraphVertexDescriptor("C", x=2.0, y=0.0),
        ]
        edges = [
            GraphEdgeDescriptor("e1", "A", "B"),
            GraphEdgeDescriptor("e2", "B", "C"),
        ]
        state = GraphState("Line", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "convex_hull", {})

        hull = result.get("hull", [])
        self.assertEqual(len(hull), 2)

    def test_convex_hull_empty_graph(self) -> None:
        """Graph with no positioned vertices."""
        vertices = [
            GraphVertexDescriptor("A"),  # no x, y
            GraphVertexDescriptor("B"),
        ]
        state = GraphState("Empty", vertices, [], directed=False)
        result = GraphAnalyzer.analyze(state, "convex_hull", {})

        hull = result.get("hull", [])
        self.assertEqual(len(hull), 0)


class TestAnalyzeGraphPointInHull(unittest.TestCase):
    """Tests for point_in_hull operation in analyze_graph."""

    def test_point_inside_graph_hull(self) -> None:
        """Point inside hull returns True."""
        vertices = [
            GraphVertexDescriptor("A", x=0.0, y=0.0),
            GraphVertexDescriptor("B", x=2.0, y=0.0),
            GraphVertexDescriptor("C", x=1.0, y=2.0),
        ]
        edges = [GraphEdgeDescriptor("e1", "A", "B")]
        state = GraphState("Triangle", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "point_in_hull", {"x": 1.0, "y": 0.5})

        self.assertNotIn("error", result)
        self.assertTrue(result.get("inside"))

    def test_point_outside_graph_hull(self) -> None:
        """Point outside hull returns False."""
        vertices = [
            GraphVertexDescriptor("A", x=0.0, y=0.0),
            GraphVertexDescriptor("B", x=2.0, y=0.0),
            GraphVertexDescriptor("C", x=1.0, y=2.0),
        ]
        edges = [GraphEdgeDescriptor("e1", "A", "B")]
        state = GraphState("Triangle", vertices, edges, directed=False)
        result = GraphAnalyzer.analyze(state, "point_in_hull", {"x": 5.0, "y": 5.0})

        self.assertFalse(result.get("inside"))

    def test_point_in_hull_missing_params(self) -> None:
        """Missing x or y returns error."""
        vertices = [GraphVertexDescriptor("A", x=0.0, y=0.0)]
        state = GraphState("G", vertices, [], directed=False)
        result = GraphAnalyzer.analyze(state, "point_in_hull", {"x": 1.0})

        self.assertIn("error", result)

    def test_point_on_hull_boundary(self) -> None:
        """Point on hull boundary returns True."""
        vertices = [
            GraphVertexDescriptor("A", x=0.0, y=0.0),
            GraphVertexDescriptor("B", x=2.0, y=0.0),
            GraphVertexDescriptor("C", x=1.0, y=2.0),
        ]
        edges = [GraphEdgeDescriptor("e1", "A", "B")]
        state = GraphState("Triangle", vertices, edges, directed=False)
        # Midpoint of edge A-B
        result = GraphAnalyzer.analyze(state, "point_in_hull", {"x": 1.0, "y": 0.0})

        self.assertTrue(result.get("inside"))


if __name__ == "__main__":
    unittest.main()
