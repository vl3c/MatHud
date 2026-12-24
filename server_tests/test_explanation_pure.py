"""The parts of explanation mode that need no browser: the copy, the split into layers, the view, the watch."""

from __future__ import annotations

from typing import Any, List, Set, Tuple
from unittest.mock import MagicMock

import pytest

from explanation.drawing_watch import DrawingWatch
from explanation.explanation import Step
from explanation.player import Player
from explanation.scene_copy import SceneCopy, SplitScene
from explanation.view_fit import Needs, fitted_view, needs_of
from server_tests import client_renderer  # noqa: F401  (installs the browser stubs)
from tools.function_registry import FunctionRegistry
from view.canvas import Canvas
from view.coordinate_mapper import CoordinateMapper

SIZE = 400


@pytest.fixture
def canvas() -> Canvas:
    return Canvas(SIZE, SIZE, draw_enabled=False)


def run(canvas: Canvas, tool: str, **args: Any) -> Any:
    return FunctionRegistry.get_available_functions(canvas, MagicMock())[tool](**args)


def add_triangle(canvas: Canvas, name: str = "ABC", dx: float = 0) -> None:
    corners = [{"x": dx, "y": 0}, {"x": dx + 4, "y": 0}, {"x": dx, "y": 3}]
    run(canvas, "create_polygon", vertices=corners, polygon_type="triangle", name=name)


def shown(split: SplitScene, bright: bool) -> Set[str]:
    return {drawable.name for drawable, is_bright in split.objects if is_bright == bright}


# ------------------- The copy -------------------


def test_the_copy_shares_nothing_with_the_canvas(canvas: Canvas) -> None:
    add_triangle(canvas)
    run(canvas, "draw_function", function_string="x^2", name="f")
    scene = SceneCopy(canvas.drawable_manager)
    originals = {id(drawable) for drawable in canvas.get_drawables()}
    assert scene.drawables and not originals & {id(drawable) for drawable in scene.drawables}
    triangle = next(drawable for drawable in scene.drawables if drawable.name == "ABC")
    copies = {id(drawable) for drawable in scene.drawables}
    assert all(id(part) in copies for part in scene.parts_of(triangle)), "its sides are the copied segments"


def test_the_copy_keeps_the_drawing_order(canvas: Canvas) -> None:
    add_triangle(canvas)
    run(canvas, "create_circle", center_x=0, center_y=0, radius=2, name="O")
    run(canvas, "create_colored_area", drawable1_name="AB", drawable2_name="CA")
    original = [
        (drawable.get_class_name(), drawable.name)
        for drawable in canvas.drawable_manager.drawables.get_renderables_with_layering()
    ]
    split = SceneCopy(canvas.drawable_manager).split(Step())
    assert [(drawable.get_class_name(), drawable.name) for drawable, _ in split.objects] == original


def test_slider_values_stay_as_they_were(canvas: Canvas) -> None:
    run(canvas, "set_parameter", name="a", value=1.5, min=0, max=4, step=None)
    scene = SceneCopy(canvas.drawable_manager)
    run(canvas, "set_parameter", name="a", value=3, min=None, max=None, step=None)
    assert scene.slider_values() == {"a": 1.5}
    assert scene.slider_texts == (("a", "1.5"),)


def test_the_outline_of_a_plot_is_what_it_is_drawn_with(canvas: Canvas) -> None:
    run(canvas, "plot_bars", values=[3, 5], labels_below=["a", "b"], name="B")
    run(canvas, "plot_scatter", x_data=[1, 2], y_data=[3, 4], name="S")
    shape = {"distribution_type": "normal", "distribution_params": {"mean": 0, "sigma": 1}}
    run(canvas, "plot_distribution", **shape, name="N")
    scene = SceneCopy(canvas.drawable_manager)
    kinds = {name: {part.get_class_name() for part in scene.outline_of(scene.named([name])[0])} for name in "BSN"}
    assert "Bar" in kinds["B"] and "ScatterPlot" in kinds["S"] and "Function" in kinds["N"], kinds


# ------------------- Focus and hide -------------------


def test_no_focus_leaves_everything_bright(canvas: Canvas) -> None:
    add_triangle(canvas)
    split = SceneCopy(canvas.drawable_manager).split(Step())
    assert not split.has_focus
    assert shown(split, False) == set()
    assert shown(split, True) == {"A", "B", "C", "AB", "BC", "CA"}


def test_a_figure_in_focus_brings_its_sides_and_corners(canvas: Canvas) -> None:
    add_triangle(canvas)
    run(canvas, "create_point", x=9, y=9, name="D")
    split = SceneCopy(canvas.drawable_manager).split(Step(focus=("ABC",)))
    assert shown(split, True) == {"A", "B", "C", "AB", "BC", "CA"}
    assert shown(split, False) == {"D"}
    assert [drawable.name for drawable in split.named] == ["ABC"]


def test_a_side_in_focus_leaves_the_others_faded(canvas: Canvas) -> None:
    add_triangle(canvas)
    split = SceneCopy(canvas.drawable_manager).split(Step(focus=("AB",)))
    assert shown(split, True) == {"A", "B", "AB"}


def test_a_segment_and_a_vector_of_one_name_both_light_up(canvas: Canvas) -> None:
    run(canvas, "create_segment", x1=0, y1=0, x2=3, y2=1, name="AB")
    run(canvas, "create_vector", origin_x=0, origin_y=0, tip_x=3, tip_y=1, name="AB")
    split = SceneCopy(canvas.drawable_manager).split(Step(focus=("AB",)))
    assert {drawable.get_class_name() for drawable, is_bright in split.objects if is_bright} == {
        "Point",
        "Segment",
        "Vector",
    }


def test_hiding_a_figure_hides_its_sides(canvas: Canvas) -> None:
    add_triangle(canvas)
    run(canvas, "create_point", x=9, y=9, name="D")
    split = SceneCopy(canvas.drawable_manager).split(Step(hide=("ABC",)))
    assert shown(split, True) == {"D"}


def test_hiding_keeps_what_something_else_is_drawn_through(canvas: Canvas) -> None:
    add_triangle(canvas)
    run(canvas, "create_segment", x1=0, y1=0, x2=-3, y2=-3, name="AD")
    split = SceneCopy(canvas.drawable_manager).split(Step(hide=("ABC",)))
    assert shown(split, True) == {"A", "D", "AD"}


def test_hiding_what_is_drawn_by_itself_leaves_what_it_stands_on(canvas: Canvas) -> None:
    run(canvas, "create_segment", x1=0, y1=0, x2=4, y2=0, name="AB")
    run(canvas, "create_segment", x1=0, y1=0, x2=0, y2=3, name="AC")
    run(canvas, "create_angle", vx=0, vy=0, p1x=4, p1y=0, p2x=0, p2y=3)
    run(canvas, "create_vector", origin_x=0, origin_y=0, tip_x=5, tip_y=5, name="AD")
    run(canvas, "draw_function", function_string="x^2", name="f")
    run(canvas, "create_colored_area", drawable1_name="f", drawable2_name=None, left_bound=0, right_bound=2)
    scene = SceneCopy(canvas.drawable_manager)
    everything = shown(scene.split(Step()), True)
    area_name = next(d.name for d in scene.drawables if d.get_class_name() == "FunctionsBoundedColoredArea")
    angle = canvas.drawable_manager.drawables.Angles[0].name
    for name in (angle, area_name, "AB", "AD"):
        assert everything - shown(scene.split(Step(hide=(name,))), True) == {name}


def test_an_angle_goes_with_the_figure_it_is_a_corner_of(canvas: Canvas) -> None:
    add_triangle(canvas)
    run(canvas, "create_angle", vx=0, vy=0, p1x=4, p1y=0, p2x=0, p2y=3)
    split = SceneCopy(canvas.drawable_manager).split(Step(hide=("ABC",)))
    assert split.objects == ()


def test_an_outer_angle_does_not_keep_a_hidden_triangle(canvas: Canvas) -> None:
    add_triangle(canvas)
    run(canvas, "create_segment", x1=4, y1=0, x2=8, y2=0, name="BD")
    for vertex, first, second in (((0, 0), (4, 0), (0, 3)), ((4, 0), (0, 0), (0, 3)), ((4, 0), (0, 3), (8, 0))):
        arms = {"p1x": first[0], "p1y": first[1], "p2x": second[0], "p2y": second[1]}
        run(canvas, "create_angle", vx=vertex[0], vy=vertex[1], **arms)
    split = SceneCopy(canvas.drawable_manager).split(Step(hide=("ABC",)))
    outer = canvas.drawable_manager.drawables.Angles[-1].name
    assert shown(split, True) == {"B", "C", "D", "BC", "BD", outer}


def test_an_angle_stays_while_its_arms_do(canvas: Canvas) -> None:
    add_triangle(canvas)
    corners = [{"x": 0, "y": 0}, {"x": 4, "y": 0}, {"x": 5, "y": 5}, {"x": 0, "y": 3}]
    run(canvas, "create_polygon", vertices=corners, polygon_type="quadrilateral", name="ABDC")
    run(canvas, "create_angle", vx=0, vy=0, p1x=4, p1y=0, p2x=0, p2y=3)
    split = SceneCopy(canvas.drawable_manager).split(Step(hide=("ABC", "BCD")))
    angle = canvas.drawable_manager.drawables.Angles[0].name
    assert {"AB", "CA", angle} <= shown(split, True)
    assert "BC" not in shown(split, True)


def test_a_hidden_triangle_leaves_the_origin_of_a_vector(canvas: Canvas) -> None:
    add_triangle(canvas)
    run(canvas, "create_vector", origin_x=0, origin_y=0, tip_x=5, tip_y=5, name="AD")
    split = SceneCopy(canvas.drawable_manager).split(Step(hide=("ABC",)))
    assert shown(split, True) == {"A", "D", "AD"}


def test_hiding_a_point_hides_only_the_point(canvas: Canvas) -> None:
    add_triangle(canvas)
    split = SceneCopy(canvas.drawable_manager).split(Step(hide=("A",)))
    assert shown(split, True) == {"B", "C", "AB", "BC", "CA"}


def test_a_hidden_object_is_not_shown_in_focus_either(canvas: Canvas) -> None:
    add_triangle(canvas)
    split = SceneCopy(canvas.drawable_manager).split(Step(focus=("ABC",), hide=("AB",)))
    assert "AB" not in shown(split, True) | shown(split, False)
    assert shown(split, True) == {"A", "B", "C", "BC", "CA"}


@pytest.mark.parametrize("representation, part", [("continuous", "FunctionsBoundedColoredArea"), ("discrete", "Bar")])
def test_a_distribution_in_focus_brings_its_curve_or_bars(canvas: Canvas, representation: str, part: str) -> None:
    run(
        canvas,
        "plot_distribution",
        name="dist",
        representation=representation,
        distribution_type="normal",
        distribution_params={"mean": 0, "sigma": 1},
    )
    add_triangle(canvas)
    split = SceneCopy(canvas.drawable_manager).split(Step(focus=("dist",)))
    bright = {drawable.get_class_name() for drawable, is_bright in split.objects if is_bright}
    faded = {drawable.get_class_name() for drawable, is_bright in split.objects if not is_bright}
    assert part in bright and part not in faded
    assert faded == {"Point", "Segment"}


# ------------------- The view -------------------


def mapper(scale: float = 20.0) -> CoordinateMapper:
    result = CoordinateMapper(SIZE, SIZE)
    result.scale_factor = scale
    return result


def places(view: Tuple[float, float, float], points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    moved = mapper(view[0])
    moved.offset.x, moved.offset.y = view[1], view[2]
    return [moved.math_to_screen(x, y) for x, y in points]


def assert_in_the_middle(shown_places: List[Tuple[float, float]]) -> None:
    """With a margin, which is wider on the right, where point names are written."""
    assert all(39.9 <= x <= SIZE - 89.9 and 39.9 <= y <= SIZE - 39.9 for x, y in shown_places)


def test_what_is_in_sight_keeps_the_view() -> None:
    assert fitted_view(Needs(points=[(-9, -9), (9, 9)]), mapper()) is None
    assert fitted_view(Needs(), mapper()) is None


def test_what_fits_is_moved_into_sight_without_a_zoom() -> None:
    points = [(12.0, 0.0), (14.0, 3.0)]
    view = fitted_view(Needs(points=points), mapper())
    assert view is not None and view[0] == 20.0
    assert_in_the_middle(places(view, points))


def test_what_is_too_large_is_zoomed_out_to() -> None:
    points = [(-30.0, 0.0), (30.0, 3.0)]
    view = fitted_view(Needs(points=points), mapper())
    assert view is not None and view[0] < 20.0
    assert_in_the_middle(places(view, points))


def test_what_is_tiny_is_zoomed_in_to_but_a_point_is_not() -> None:
    view = fitted_view(Needs(points=[(1.0, 1.0), (1.2, 1.1)]), mapper())
    assert view is not None and view[0] > 20.0
    assert fitted_view(Needs(points=[(1.0, 1.0)]), mapper()) is None


def test_the_bar_takes_its_room_from_the_view() -> None:
    needs = Needs(points=[(0.0, -8.0)])
    assert fitted_view(needs, mapper()) is None
    view = fitted_view(needs, mapper(), bottom_inset=100)
    assert view is not None
    assert places(view, needs.points)[0][1] <= SIZE - 100


def test_part_of_an_endless_curve_is_enough() -> None:
    shown_part = [(x / 4, (x / 4) ** 2) for x in range(-40, 41)]
    assert fitted_view(Needs(curves=[(shown_part, 0.0)]), mapper()) is None
    far = [(x, y + 500) for x, y in shown_part]
    assert fitted_view(Needs(curves=[(far, 0.0)]), mapper()) is not None


@pytest.mark.parametrize(
    "tool, args, name",
    [
        ("draw_function", {"function_string": "1/x"}, "f"),
        ("draw_function", {"function_string": "x^3", "left_bound": -2, "right_bound": 2}, "f"),
        ("create_circle", {"center_x": 1, "center_y": 1, "radius": 3}, None),
        ("create_ellipse", {"center_x": 1, "center_y": 1, "radius_x": 3, "radius_y": 2}, None),
        ("draw_parametric_function", {"x_expression": "3*cos(t)", "y_expression": "3*sin(t)"}, "p"),
        ("plot_histogram", {"data": [1, 2, 2, 3]}, "h"),
        ("plot_box", {"data": [1, 2, 2, 3, 9]}, "b"),
        ("plot_scatter", {"x_data": [1, 2, 3], "y_data": [3, 1, 2]}, "s"),
        ("plot_bars", {"values": [1, 2], "labels_below": ["a", "b"]}, "bars"),
        ("plot_sequence", {"expression": "8/n", "start": 1, "end": 8}, "u"),
        ("plot_cobweb", {"function": "x/2 + 3", "x0": -2}, "w"),
        ("create_label", {"x": 1, "y": 1, "text": "hi"}, "L"),
    ],
)
def test_every_kind_in_the_middle_keeps_the_view(canvas: Canvas, tool: str, args: Any, name: Any) -> None:
    run(canvas, tool, name=name, **args)
    scene = SceneCopy(canvas.drawable_manager)
    needs = needs_of(scene.drawables, scene.parts_of, (-10, 10, -10, 10))
    assert needs.points or needs.curves
    assert fitted_view(needs, mapper()) is None


def test_a_curve_far_from_the_view_is_brought_into_it(canvas: Canvas) -> None:
    run(canvas, "draw_function", function_string="x^2/50 + 300", name="f", left_bound=50, right_bound=60)
    scene = SceneCopy(canvas.drawable_manager)
    needs = needs_of(scene.drawables, scene.parts_of, (-10, 10, -10, 10))
    view = fitted_view(needs, mapper())
    assert view is not None
    assert all(0 <= x <= SIZE and 0 <= y <= SIZE for x, y in places(view, [(50, 350), (60, 372)]))


def view_of(canvas: Canvas, name: str) -> Any:
    scene = SceneCopy(canvas.drawable_manager)
    return fitted_view(needs_of(scene.named([name]), scene.parts_of, (-10, 10, -10, 10)), mapper())


@pytest.mark.parametrize(
    "function",
    ["100*(x-1)*(x-2)", "50*x + 12", "500*(x-0.3)^2", "50*(x-1)*(x-2)*(x-3)", "1000*x", "tan(x)", "exp(20*x)", "1/x"],
)
def test_a_steep_graph_in_sight_keeps_the_view(canvas: Canvas, function: str) -> None:
    run(canvas, "draw_function", function_string=function, name="f")
    assert view_of(canvas, "f") is None


@pytest.mark.parametrize("function", ["10^6 + x", "exp(x) + 5000", "x^2 + 40", "sqrt(x - 30)", "ln(x - 500)"])
def test_a_graph_out_of_sight_comes_into_it(canvas: Canvas, function: str) -> None:
    run(canvas, "draw_function", function_string=function, name="f")
    view = view_of(canvas, "f")
    assert view is not None
    assert view[0] >= 20.0 / 20, "never so far out that all is a speck"
    curve = canvas.drawable_manager.drawables.Functions[0].function
    seen = 0
    for step in range(-2000, 2001):
        try:
            x, y = places(view, [(step / 2, curve(step / 2))])[0]
        except Exception:
            continue
        seen += 0 <= x <= SIZE and 0 <= y <= SIZE
    assert seen


@pytest.mark.parametrize("radius", [0.4, 0.9, 1.7, 3])
@pytest.mark.parametrize("scale", [10, 20, 40])
def test_a_semicircle_is_never_cut_off(canvas: Canvas, radius: float, scale: float) -> None:
    run(canvas, "draw_function", function_string=f"sqrt({radius}^2 - x^2)", name="f")
    scene = SceneCopy(canvas.drawable_manager)
    half = SIZE / 2 / scale
    needs = needs_of(scene.named(["f"]), scene.parts_of, (-half, half, -half, half))
    view = fitted_view(needs, mapper(scale)) or (scale, 0, 0)
    assert 2 * radius * view[0] >= 35, "large enough to see"
    ends = places(view, [(-radius, 0), (0, radius), (radius, 0)])
    assert all(0 <= x <= SIZE and 0 <= y <= SIZE for x, y in ends)


def test_a_small_object_keeps_its_surroundings() -> None:
    points = [(3.0, 3.0), (4.0, 3.0)]
    view = fitted_view(Needs(points=points), mapper())
    assert view is not None and 40 <= view[0] <= 100


def test_part_of_a_huge_curve_is_shown_in_the_middle(canvas: Canvas) -> None:
    run(canvas, "draw_function", function_string="20*x^2 + 1000", name="f")
    view = view_of(canvas, "f")
    assert view is not None and view[0] == 20.0
    (x, y) = places(view, [(0, 1000)])[0]
    assert abs(x - SIZE / 2) <= 30 and abs(y - SIZE / 2) <= 1


def test_a_curve_that_runs_far_away_keeps_the_view(canvas: Canvas) -> None:
    run(canvas, "draw_parametric_function", x_expression="t", y_expression="exp(t)", t_min=0, t_max=20, name="p")
    assert view_of(canvas, "p") is None


@pytest.mark.parametrize(
    "tool, args",
    [
        ("draw_parametric_function", {"x_expression": "0.02*cos(t)", "y_expression": "0.02*sin(t)"}),
        ("draw_function", {"function_string": "x", "left_bound": 0, "right_bound": 0.5}),
    ],
)
def test_a_tiny_curve_is_enlarged(canvas: Canvas, tool: str, args: Any) -> None:
    run(canvas, tool, name="p", **args)
    view = view_of(canvas, "p")
    assert view is not None and view[0] > 20.0


@pytest.mark.parametrize("points", [[(0.3, 0.4), (0.3, 0.39999999999999997)], [(0.0, 0.0), (1e-17, 0.0)]])
def test_two_points_that_only_rounding_keeps_apart_are_one_place(points: List[Tuple[float, float]]) -> None:
    assert fitted_view(Needs(points=points), mapper()) is None


def test_an_area_given_by_an_expression_is_brought_into_sight(canvas: Canvas) -> None:
    run(canvas, "create_circle", center_x=100, center_y=0, radius=3, name="A")
    circle = canvas.drawable_manager.drawables.Circles[0].name
    add_triangle(canvas, "BCD", dx=101)
    run(canvas, "create_region_colored_area", expression=f"{circle} - BCD")
    scene = SceneCopy(canvas.drawable_manager)
    area = [drawable for drawable in scene.drawables if drawable.get_class_name() == "ClosedShapeColoredArea"]
    view = fitted_view(needs_of(area, scene.parts_of, (-10, 10, -10, 10)), mapper())
    assert view is not None
    assert_in_the_middle(places(view, [(97, 0), (100, 3), (100, -3)]))


# ------------------- Steps, and noticing a change -------------------


def test_the_player_stays_within_its_steps() -> None:
    player = Player(3)
    assert player.go_to(5) and player.index == 2
    assert not player.go_to(2)
    assert player.go_to(-1) and player.index == 0


def test_the_watch_sees_changes_of_the_drawing(canvas: Canvas) -> None:
    add_triangle(canvas)
    watch = DrawingWatch(canvas)
    assert not watch.is_drawing_changed()
    run(canvas, "translate_object", name="A", x_offset=1, y_offset=0)
    assert watch.is_drawing_changed()
    canvas.undo()
    assert not watch.is_drawing_changed(), "undo brings the same drawing back"


def test_an_animation_that_ends_is_no_change_but_a_new_one_is(canvas: Canvas) -> None:
    run(canvas, "set_parameter", name="a", value=1, min=0, max=4, step=None)
    parameters = canvas.drawable_manager.parameter_manager
    parameters.animator = MagicMock(running=True)
    watch = DrawingWatch(canvas)
    parameters.apply_live_value("a", 2)
    assert not watch.is_drawing_changed()
    parameters.animator.running = False
    assert not watch.is_drawing_changed()
    parameters.apply_live_value("a", 3)
    assert watch.is_drawing_changed(), "moved by hand after the animation"
    parameters.apply_live_value("a", 2)
    assert not watch.is_drawing_changed()
    parameters.animator.running = True
    assert watch.is_drawing_changed(), "somebody wants to see it move"


def test_a_new_object_counts_while_a_slider_runs(canvas: Canvas) -> None:
    canvas.drawable_manager.parameter_manager.animator = MagicMock(running=True)
    watch = DrawingWatch(canvas)
    run(canvas, "create_point", x=1, y=1, name="A")
    assert watch.is_drawing_changed()


def test_the_watch_leaves_out_datasets_and_the_view(canvas: Canvas) -> None:
    add_triangle(canvas)
    watch = DrawingWatch(canvas)
    canvas.drawable_manager.dataset_manager.create_dataset("people", "a,b\n1,2")
    canvas.coordinate_mapper.scale_factor *= 2
    assert not watch.is_drawing_changed()
    assert watch.is_view_changed()
    watch.note_view()
    assert not watch.is_view_changed()


# ------------------- What the canvas draws from -------------------


def test_a_deleted_angle_is_no_longer_drawn(canvas: Canvas) -> None:
    add_triangle(canvas)
    run(canvas, "create_angle", vx=0, vy=0, p1x=4, p1y=0, p2x=0, p2y=3)
    angle = canvas.drawable_manager.drawables.Angles[0]
    run(canvas, "delete_object", name=angle.name, object_type="angle")
    drawn = canvas.drawable_manager.drawables.get_renderables_with_layering()
    assert all(drawable.get_class_name() != "Angle" for drawable in drawn)


def test_the_bars_of_a_distribution_are_drawn_at_once(canvas: Canvas, monkeypatch: pytest.MonkeyPatch) -> None:
    drawn: List[int] = []
    bars = canvas.drawable_manager.drawables.get_by_class_name
    canvas.draw_enabled = True
    monkeypatch.setattr(canvas, "draw", lambda *_: drawn.append(len(bars("Bar"))))
    run(
        canvas,
        "plot_distribution",
        distribution_type="binomial",
        distribution_params={"n": 5, "p": 0.5},
        representation="discrete",
    )
    assert drawn and drawn[-1] == 6
