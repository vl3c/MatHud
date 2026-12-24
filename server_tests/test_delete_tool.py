"""delete_object: every kind of object by name, names that fit several objects, and what it answers.

The browser side runs here on a real Canvas without drawing (``client_renderer`` installs the browser stub).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pytest

from server.functions_definitions import FUNCTIONS
from server.retired_tools import RETIRED_DELETE_TOOLS
from server.tool_loading import _not_loaded_message
from server.tool_search.api_search import fallback_tool_names
from server.tool_search.service import ToolSearchService
from server_tests import client_renderer  # noqa: F401  (installs the browser stubs)
from server_tests.test_drawable_wiring import _drawable_buckets
from tools import delete_tool
from tools.result_processor import ResultProcessor
from view.canvas import Canvas

INTENTS_DIR = Path(__file__).resolve().parent.parent / "server" / "tool_search" / "intents"


@pytest.fixture
def canvas() -> Canvas:
    return Canvas(500, 500, draw_enabled=False)


@pytest.fixture(scope="module")
def service() -> ToolSearchService:
    return ToolSearchService(client=None)


def _delete(canvas: Canvas, name: str, object_type: Optional[str] = None) -> Any:
    return delete_tool.delete_object_tool(canvas)(name, object_type)


def _names(canvas: Canvas, *class_names: str) -> List[str]:
    return sorted(
        drawable.name
        for drawable in canvas.drawable_manager.drawables.get_all()
        if not class_names or drawable.get_class_name() in class_names
    )


def _graph(
    canvas: Canvas,
    name: str,
    names: List[str],
    directed: bool = False,
    edges: Sequence[Tuple[int, int]] = ((0, 1),),
) -> None:
    canvas.drawable_manager.graph_manager.generate_graph(
        name=name,
        graph_type="dag" if directed else "graph",
        vertices=[{"name": vertex, "x": 20 + 5 * i, "y": i} for i, vertex in enumerate(names)],
        edges=[{"source": source, "target": target} for source, target in edges],
        adjacency_matrix=None,
        directed=directed,
        root=None,
        layout=None,
        placement_box=None,
        metadata=None,
    )


# How to draw one object of each type, and its name.
def _scenes() -> Dict[str, Callable[[Canvas], Any]]:
    def managers(canvas: Canvas) -> Any:
        return canvas.drawable_manager

    return {
        "point": lambda c: managers(c).point_manager.create_point(1, 1, name="P"),
        "segment": lambda c: managers(c).segment_manager.create_segment(0, 0, 3, 0, name="PQ"),
        "vector": lambda c: managers(c).vector_manager.create_vector(0, 0, 3, 0, name="PQ"),
        "polygon": lambda c: managers(c).polygon_manager.create_polygon(
            [(0, 0), (3, 0), (3, 3)], polygon_type="triangle", name="PQR"
        ),
        "angle": lambda c: managers(c).angle_manager.create_angle(0, 0, 3, 0, 3, 3),
        "circle": lambda c: managers(c).circle_manager.create_circle(0, 0, 2, name="P"),
        "circle_arc": lambda c: managers(c).arc_manager.create_circle_arc(
            center_x=0, center_y=0, radius=2, point1_x=2, point1_y=0, point2_x=0, point2_y=2
        ),
        "ellipse": lambda c: managers(c).ellipse_manager.create_ellipse(0, 0, 3, 2, name="P"),
        "label": lambda c: managers(c).label_manager.create_label(1, 1, "hello", name="note"),
        "function": lambda c: managers(c).function_manager.draw_function("x^2", name="f"),
        "colored_area": lambda c: (
            managers(c).function_manager.draw_function("x^2", name="f"),
            managers(c).colored_area_manager.create_colored_area("f", None, -1, 1),
        )[-1],
        "graph": lambda c: _graph(c, "G", ["A", "B"]),
        "plot": lambda c: managers(c).statistics_manager.plot_bars(name="S", values=[1, 2], labels_below=["a", "b"]),
        "parameter": lambda c: managers(c).parameter_manager.set_parameter("k", 2),
        "dataset": lambda c: managers(c).dataset_manager.create_dataset("d", "x,y\n1,2"),
    }


def _object_of_type(canvas: Canvas, object_type: str) -> Any:
    return next(
        drawable
        for drawable in canvas.drawable_manager.drawables.get_all()
        if drawable.get_class_name() in delete_tool.DELETABLE_CLASSES and delete_tool._type_of(drawable) == object_type
    )


class TestEveryKind:
    def test_every_drawable_class_can_be_deleted(self) -> None:
        classes = {bucket[:-1] for bucket in _drawable_buckets()}
        # Bars belong to their chart, and a construction is a record of how points were placed, with
        # nothing drawn. "Graph" is a base class that names a kind.
        assert classes - {"Bar", "Construction"} == set(delete_tool.DELETABLE_CLASSES) - {"Graph"}

    def test_every_type_has_a_scene_here(self) -> None:
        assert set(_scenes()) == set(delete_tool.OBJECT_TYPES)

    @pytest.mark.parametrize("with_type", [True, False])
    @pytest.mark.parametrize("object_type", list(_scenes()))
    def test_deletes_in_one_undo_step(self, canvas: Canvas, object_type: str, with_type: bool) -> None:
        _scenes()[object_type](canvas)
        target = _object_of_type(canvas, object_type)
        before = _names(canvas)
        history = canvas.undo_redo_manager
        undo_steps = len(history.undo_stack)

        # As the chat runs its tools (ResultProcessor): one batch, marked changed when the canvas is.
        canvas.begin_undo_batch()
        answer = _delete(canvas, target.name, object_type if with_type else None)
        canvas.set_undo_batch_changed(canvas.state_differs_from_undo_batch_baseline())
        canvas.end_undo_batch()

        words = delete_tool.DELETABLE_CLASSES[target.get_class_name()].words
        assert answer == f"Deleted the {words} {target.name}."
        assert target not in canvas.drawable_manager.drawables.get_all()
        assert len(history.undo_stack) == undo_steps + 1
        canvas.undo()
        assert _names(canvas) == before

    def test_every_kind_of_function(self, canvas: Canvas) -> None:
        managers = canvas.drawable_manager
        managers.piecewise_function_manager.draw_piecewise_function(
            [{"expression": "x", "left": None, "right": 0, "left_inclusive": True, "right_inclusive": True}], name="p"
        )
        managers.parametric_function_manager.draw_parametric_function("cos(t)", "sin(t)", name="c")
        managers.polar_function_manager.draw_polar_function("1 + cos(θ)", name="r")
        managers.implicit_curve_manager.draw_implicit_curve("x^2 + y^2 = 4", name="i")
        for name, words in (
            ("p", "piecewise function"),
            ("c", "parametric function"),
            ("r", "polar function"),
            ("i", "implicit curve"),
        ):
            assert _delete(canvas, name, "function") == f"Deleted the {words} {name}."
        assert _names(canvas) == []


class TestNames:
    def test_one_name_for_two_kinds_needs_the_type(self, canvas: Canvas) -> None:
        managers = canvas.drawable_manager
        managers.segment_manager.create_segment(0, 0, 3, 0, name="AB")
        managers.vector_manager.create_vector(0, 0, 3, 0, name="AB")
        with pytest.raises(
            ValueError, match=r"the segment AB and the vector AB; give object_type \(segment or vector\)"
        ):
            _delete(canvas, "AB")
        assert _names(canvas, "Segment", "Vector") == ["AB", "AB"]
        assert _delete(canvas, "AB", "vector") == "Deleted the vector AB."
        assert _names(canvas, "Segment", "Vector") == ["AB"]

    def test_a_segment_backwards(self, canvas: Canvas) -> None:
        canvas.drawable_manager.segment_manager.create_segment(0, 0, 3, 0, name="AB")
        assert _delete(canvas, "BA", "segment") == "Deleted the segment AB."

    @pytest.mark.parametrize("name", ["Paris-Rome", "Rome-Paris", "ParisRome", "Paris - Rome", "Paris→Rome"])
    def test_an_edge_as_the_canvas_text_shows_it(self, canvas: Canvas, name: str) -> None:
        _graph(canvas, "G", ["Paris", "Rome"])
        assert _names(canvas, "Segment") != []
        assert str(_delete(canvas, name, "segment")).startswith("Deleted the segment ")
        assert _names(canvas, "Segment") == []

    def test_a_directed_edge_only_in_its_direction(self, canvas: Canvas) -> None:
        _graph(canvas, "G", ["A", "B"], directed=True)
        with pytest.raises(ValueError, match="nothing on the canvas is named 'B->A'"):
            _delete(canvas, "B->A")
        assert _delete(canvas, "A->B", "edge") == "Deleted the vector AB."

    @pytest.mark.parametrize("directed", [False, True])
    def test_two_edges_whose_ends_spell_one_name(self, canvas: Canvas, directed: bool) -> None:
        # Edges 11-2 and 1-12
        _graph(canvas, "G", ["11", "2", "1", "12"], directed=directed, edges=[(0, 1), (2, 3)])
        kind, sign, object_type = ("Vector", "->", "vector") if directed else ("Segment", "-", "segment")
        assert _names(canvas, kind) == ["112", "112"]
        with pytest.raises(ValueError, match=f"give 11{sign}2 or 1{sign}12 as the name"):
            _delete(canvas, "112", object_type)
        assert _names(canvas, kind) == ["112", "112"]
        assert _delete(canvas, f"1{sign}12", object_type) == (
            f"Deleted the {object_type} 112 (1{sign}12). "
            f"Another object with this name is still there: the {object_type} 112 (11{sign}2)."
        )
        assert _delete(canvas, "112", object_type) == f"Deleted the {object_type} 112."

    def test_a_four_sided_polygon_by_its_corners_in_turn(self, canvas: Canvas) -> None:
        canvas.drawable_manager.polygon_manager.create_polygon(
            [(0, 0), (3, 0), (3, 3), (0, 3)], polygon_type="rectangle", name="ABCD"
        )
        with pytest.raises(ValueError, match="nothing on the canvas is named 'ACBD'"):
            _delete(canvas, "ACBD")
        for wrong in ("triangle", "hexagon"):
            with pytest.raises(ValueError, match=f"no {wrong} is named 'ABCD', but the rectangle ABCD is"):
                _delete(canvas, "ABCD", wrong)
        assert _delete(canvas, "CBAD", "quadrilateral") == "Deleted the rectangle ABCD."

    def test_a_word_for_one_kind_of_function_fits_only_that_kind(self, canvas: Canvas) -> None:
        canvas.drawable_manager.function_manager.draw_function("x", name="f")
        with pytest.raises(ValueError, match="no polar function is named 'f', but the function f is"):
            _delete(canvas, "f", "polar function")
        assert _delete(canvas, "f(x)", "curve") == "Deleted the function f."

    def test_polygon_corners_in_another_order(self, canvas: Canvas) -> None:
        canvas.drawable_manager.polygon_manager.create_polygon(
            [(0, 0), (3, 0), (3, 3)], polygon_type="triangle", name="ABC"
        )
        with pytest.raises(ValueError, match="nothing on the canvas is named 'ABD'"):
            _delete(canvas, "ABD")
        assert _delete(canvas, "CAB", "triangle") == "Deleted the triangle ABC."

    def test_the_polygon_type_chooses_between_two_of_one_name(self, canvas: Canvas) -> None:
        polygons = canvas.drawable_manager.polygon_manager
        corners = [(0, 0), (3, 0), (3, 3), (0, 3)]
        polygons.create_polygon(corners, polygon_type="quadrilateral", name="ABCD")
        polygons.create_polygon(corners, polygon_type="rectangle", name="ABCD")
        assert _names(canvas, "Quadrilateral", "Rectangle") == ["ABCD", "ABCD"]
        with pytest.raises(ValueError, match=r"give object_type \(quadrilateral or rectangle\) to say which"):
            _delete(canvas, "ABCD", "polygon")
        assert (
            _delete(canvas, "ABCD", "rectangle")
            == "Deleted the rectangle ABCD. Another object with this name is still there: the quadrilateral ABCD."
        )

    def test_two_vectors_of_one_name_after_a_rename(self, canvas: Canvas) -> None:
        managers = canvas.drawable_manager
        managers.vector_manager.create_vector(0, 0, 3, 0, name="AB")
        managers.point_manager.update_point("B", new_name="C")
        managers.point_manager.create_point(5, 5, name="B")
        managers.vector_manager.create_vector(0, 0, 5, 5, name="AB")
        assert _names(canvas, "Vector") == ["AB", "AB"]
        answer = _delete(canvas, "AB", "vector")
        assert answer == (
            "Deleted the vector AB (A->B). Another object with this name is still there: the vector AB (A->C)."
        )
        # The one whose points spell AB now went first.
        left = managers.drawables.get_by_class_name("Vector")[0]
        assert (left.tip.x, left.tip.y) == (3, 0)

    @pytest.mark.parametrize("word", ["line", "Segment", "line segment"])
    def test_other_words_for_a_type(self, canvas: Canvas, word: str) -> None:
        canvas.drawable_manager.segment_manager.create_segment(0, 0, 3, 0, name="AB")
        assert _delete(canvas, "AB", word) == "Deleted the segment AB."


class TestRefusals:
    def test_nothing_has_the_name(self, canvas: Canvas) -> None:
        with pytest.raises(ValueError, match="nothing on the canvas is named 'Z'"):
            _delete(canvas, "Z", "circle")
        with pytest.raises(ValueError, match="Nothing was deleted"):
            _delete(canvas, "")

    def test_the_wrong_type_says_what_is_there(self, canvas: Canvas) -> None:
        canvas.drawable_manager.function_manager.draw_function("x", name="f")
        with pytest.raises(ValueError, match="no circle arc is named 'f', but the function f is on the canvas"):
            _delete(canvas, "f", "arc")
        assert _names(canvas) == ["f"]

    def test_an_unknown_type(self, canvas: Canvas) -> None:
        with pytest.raises(ValueError, match="'blob' is not an object type; use one of: point, segment"):
            _delete(canvas, "A", "blob")

    def test_a_bar_belongs_to_its_chart(self, canvas: Canvas) -> None:
        _scenes()["plot"](canvas)
        bar = canvas.drawable_manager.drawables.get_by_class_name("Bar")[0]
        with pytest.raises(ValueError, match="is a bar of a chart"):
            _delete(canvas, bar.name)


class TestSchema:
    def _schema(self) -> Dict[str, Any]:
        return next(tool["function"] for tool in FUNCTIONS if tool["function"]["name"] == "delete_object")

    def test_the_browser_accepts_every_type_the_schema_offers(self) -> None:
        offered = self._schema()["parameters"]["properties"]["object_type"]["enum"]
        assert None in offered
        for word in offered:
            delete_tool._read_type(word)
        assert set(delete_tool.OBJECT_TYPES) <= set(offered)

    def test_the_part_shown_by_tool_search_names_every_kind(self) -> None:
        shown = self._schema()["description"][:147]
        for word in ("point", "segment", "vector", "polygon", "angle", "circle", "arc", "ellipse", "label"):
            assert word in shown
        for word in ("function", "curve", "area", "graph", "plot", "slider"):
            assert word in shown


class TestRetiredTools:
    def test_none_is_offered(self) -> None:
        offered = {tool["function"]["name"] for tool in FUNCTIONS}
        assert not offered & set(RETIRED_DELETE_TOOLS)
        assert set(RETIRED_DELETE_TOOLS.values()) <= set(delete_tool.OBJECT_TYPES)

    def test_a_call_from_an_old_chat_is_told_what_to_use(self) -> None:
        assert "use delete_object with the object's name and object_type 'circle'" in _not_loaded_message(
            "delete_circle"
        )
        assert _not_loaded_message("zoom") == "Error: tool 'zoom' is not loaded; call search_tools first to load it."
        results: Dict[str, Any] = {}
        ResultProcessor._is_function_available("delete_circle", {}, results)
        assert results["delete_circle"] == (
            "Error: function delete_circle not found. Use delete_object with the object's name and object_type 'circle'."
        )


class TestToolSearch:
    def _top(self, service: ToolSearchService, query: str) -> str:
        return str(service.search_tools_local(query=query, max_results=5)[0]["function"]["name"])

    @pytest.mark.parametrize(
        "query",
        [
            "delete everything except the circle",
            "remove the vector",
            "erase the label",
            "delete the ellipse E",
            "remove the edge between B and C",
            "delete the slider a",
            "remove the histogram",
            "delete graph G",
            "clear the function f",
            "get rid of circle A(5)",
            "delete k",
            "delete_circle",
            "remove the old red circle",
        ],
    )
    def test_deleting_an_object(self, service: ToolSearchService, query: str) -> None:
        assert self._top(service, query) == "delete_object"

    @pytest.mark.parametrize(
        "query, tool",
        [
            ("delete everything", "clear_canvas"),
            ("remove all the shapes from the canvas", "clear_canvas"),
            ("clear the graph", "clear_canvas"),
            ("clear the graph and plot y = x^2", "clear_canvas"),
            ("clear graph g1", "delete_object"),
            ("clear the box plot", "delete_object"),
            ("take away the slider a", "delete_object"),
            ("find the area of the square after removing the circle", "calculate_area"),
            ("remove the grid lines", "set_grid_visible"),
            ("delete the workspace homework", "delete_workspace"),
            ("remove the grid", "set_grid_visible"),
            ("undo deleting the circle", "undo"),
            ("delete the workspace named triangle", "delete_workspace"),
            ("remove the triangle from the workspace", "delete_object"),
            ("draw a clear graph of sin(x)", "draw_function"),
            ("a circle is removed from a square, what area remains", "calculate_area"),
            ("remove outliers and draw a box plot", "plot_box"),
            ("remove everything inside the circle", "delete_object"),
            ("delete everything built on point A", "delete_object"),
            ("is it clear that the triangle is right", "create_polygon"),
            ("area of the square with the circle removed", "calculate_area"),
        ],
    )
    def test_other_removals(self, service: ToolSearchService, query: str, tool: str) -> None:
        assert self._top(service, query) == tool

    @pytest.mark.parametrize(
        "query",
        [
            "clear the canvas and draw f(x) = x^2",
            "Clear the canvas. Then draw f(x) = x^2 and g(x) = 2x.",
            "delete everything and plot sin(x)",
            "remove point A and plot sin(x)",
        ],
    )
    def test_the_rest_of_the_request_keeps_its_tool(self, service: ToolSearchService, query: str) -> None:
        names = [tool["function"]["name"] for tool in service.search_tools_local(query=query, max_results=5)]
        assert "draw_function" in names

    @pytest.mark.parametrize(
        "query",
        [
            "remove the circle and save the workspace",
            "load workspace test and remove the circle",
            "undo the last step and erase the triangle instead",
            "get rid of circle A(5), it's not clear",
        ],
    )
    def test_deleting_is_found_beside_another_request(self, service: ToolSearchService, query: str) -> None:
        names = [tool["function"]["name"] for tool in service.search_tools_local(query=query, max_results=5)]
        assert "delete_object" in names

    def test_the_word_match_used_when_the_api_search_finds_nothing(self) -> None:
        for query in ("delete the circle", "removing point A", "get rid of f", "wipe segment AB", "drop the octagon"):
            assert fallback_tool_names(query, 5)[0] == "delete_object", query
        assert fallback_tool_names("delete the workspace homework", 5)[0] == "delete_workspace"
        assert fallback_tool_names("clear the canvas", 5)[0] == "clear_canvas"

    @pytest.mark.parametrize("query", ["get rid of f", "get rid of the diagonal", "remove it", "delete k"])
    def test_hybrid_search_needs_no_model_for_a_deletion(
        self, service: ToolSearchService, monkeypatch: pytest.MonkeyPatch, query: str
    ) -> None:
        def fail(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("asked a model")

        monkeypatch.setenv("TOOL_SEARCH_MODE", "hybrid")
        monkeypatch.setattr(service, "_ask_model_for_tools", fail)
        assert service.search_tools(query, None, 5)[0]["function"]["name"] == "delete_object"

    def test_the_intent_rules_name_only_tools_that_exist(self) -> None:
        offered = {tool["function"]["name"] for tool in FUNCTIONS}
        for path in INTENTS_DIR.glob("*.py"):
            named = set(re.findall(r"""scores\["([a-z_]+)"\]""", path.read_text(encoding="utf-8")))
            assert named <= offered, path.name
