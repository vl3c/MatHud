"""What a step says and draws: reading it, its places and measured values, and where marks and their texts go."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock

import pytest

from explanation.drawing_check import measured_values, problems_with
from explanation.drawn_places import is_drawn_at, lines_from, places_of_relation
from explanation.explanation import MAX_SAY, Explanation, Mark, Step, read_explanation
from explanation.mark_layout import MarkDrawing, MarkLayout, place_texts, text_box
from explanation.mark_shapes import MarkShape, shape_of, shapes_of
from explanation.measured_text import angle_text, length_text, value_text
from explanation.places import Place, read_place
from managers.object_names import objects_named
from server_tests import client_renderer  # noqa: F401  (installs the browser stubs)
from tools.function_registry import FunctionRegistry
from view.canvas import Canvas

SIGHT = (0.0, 400.0, 0.0, 400.0)


@pytest.fixture
def canvas() -> Canvas:
    """A right triangle ABC with the corner at A, a circle O and the parabola f."""
    canvas = Canvas(400, 400, draw_enabled=False)
    tools = FunctionRegistry.get_available_functions(canvas, MagicMock())
    corners = [{"x": 0, "y": 0}, {"x": 4, "y": 0}, {"x": 0, "y": 3}]
    tools["create_polygon"](vertices=corners, polygon_type="triangle", name="ABC")
    tools["create_circle"](center_x=10, center_y=10, radius=2, name="O")
    tools["draw_function"](function_string="x^2", name="f")
    return canvas


def drawables(canvas: Canvas) -> List[Any]:
    return list(canvas.get_drawables())


def mark(kind: str, *at: str, text: str = "", color: str = "blue") -> Mark:
    return Mark(kind, at, text, color)


def step_entry(**changes: Any) -> Dict[str, Any]:
    return {"say": "It is so.", "formula": None, "focus": None, "hide": None, "marks": None, **changes}


def problems_of(**changes: Any) -> List[str]:
    problems: List[str] = read_explanation("Why", [step_entry(**changes)])[1]
    return problems


# ------------------- Reading what the model sent -------------------


def test_a_whole_explanation_is_read() -> None:
    marks = [{"type": "Angle", "at": ["A", "C", "B"], "text": None, "color": "gray"}]
    entry = step_entry(formula="$$a^2$$", focus=["ABC"], hide=["O"], marks=marks)
    explanation, problems = read_explanation("  Why  so ", [entry])
    assert not problems
    assert explanation.title == "Why so"
    assert explanation.steps == (
        Step("It is so.", "a^2", ("ABC",), ("O",), (Mark("angle", ("A", "C", "B"), "", "grey"),)),
    )


@pytest.mark.parametrize("formula", ["$a^2$", "$$a^2$$", "\\(a^2\\)", "\\[ a^2 \\]", "a^2"])
def test_signs_around_a_formula_are_dropped(formula: str) -> None:
    assert read_explanation("Why", [step_entry(formula=formula)])[0].steps[0].formula == "a^2"


def test_an_empty_focus_fades_nothing() -> None:
    assert read_explanation("Why", [step_entry(focus=[])])[0].steps[0].focus is None


def test_one_entry_alone_counts_as_a_list_of_it() -> None:
    entry = step_entry(focus="ABC", marks={"type": "arrow", "at": [2, 3], "text": None, "color": None})
    explanation, problems = read_explanation("Why", entry)
    assert not problems
    assert explanation.steps[0].focus == ("ABC",)
    assert explanation.steps[0].marks[0].at == ("(2, 3)",)


def test_lists_may_come_as_json_text() -> None:
    marks = [
        {"type": "length", "at": '["A", "(0, 3)"]', "text": None, "color": None},
        {"type": "arrow", "at": [{"x": 1, "y": 2.5}, "[3, 4]"], "text": None, "color": None},
        {"type": "highlight", "at": ["x-axis"], "text": None, "color": None},
    ]
    explanation, problems = read_explanation("Why", json.dumps([step_entry(marks=json.dumps(marks), focus='["f"]')]))
    assert problems == []
    (step,) = explanation.steps
    assert step.focus == ("f",)
    assert [mark.at for mark in step.marks] == [("A", "(0, 3)"), ("(1, 2.5)", "[3, 4]")], "the axes get no outline"


def test_every_problem_is_named_at_once() -> None:
    bad = step_entry(say="", marks=[{"type": "circle", "at": ["A"]}, {"type": "angle", "at": ["A", "B"]}])
    _, problems = read_explanation("", [bad, step_entry(say="x" * (MAX_SAY + 1))])
    text = "; ".join(problems)
    for part in ("title is missing", "step 1: say", "mark 1: type 'circle'", "mark 2: at", "step 2: say has 221"):
        assert part in text, part


@pytest.mark.parametrize(
    "say", ["As \\frac{1}{2} shows", "So \\(x\\) grows", "Then $x^2$ grows", "So $a = b$", "As x^{n} grows"]
)
def test_latex_in_a_sentence_is_refused(say: str) -> None:
    assert "LaTeX" in problems_of(say=say)[0]


@pytest.mark.parametrize("say", ["It costs $50 = $30 + $20.", "x² + y² = r²", "f(x) = 2x + 1"])
def test_plain_sentences_are_not_taken_for_latex(say: str) -> None:
    assert problems_of(say=say) == []


@pytest.mark.parametrize(
    ("say", "shown"),
    [
        ("(x - 1)^2 = x^2 - 2x + 1", "(x - 1)² = x² - 2x + 1"),
        ("10^(-3) and 2^10.", "10⁻³ and 2¹⁰."),
        ("PA = sqrt(3^2 + 4^2)", "PA = √(3² + 4²)"),
        ("a^{2} + b^{-1}", "a² + b⁻¹"),
        ("e^x, x^n and x^2.5", "e^x, x^n and x^2.5"),
    ],
)
def test_powers_are_written_as_people_write_them(say: str, shown: str) -> None:
    assert read_explanation("Why", [step_entry(say=say)])[0].steps[0].say == shown


@pytest.mark.parametrize(
    ("formula", "is_whole"), [("\\frac{1}{2}", True), ("\\{1, 2\\}", True), ("\\frac{1}{", False), ("}{", False)]
)
def test_a_formula_needs_all_its_braces(formula: str, is_whole: bool) -> None:
    assert (problems_of(formula=formula) == []) is is_whole


def test_the_axes_are_no_objects() -> None:
    entry = step_entry(focus=["f", "x_axis"], hide=["grid", "Y-axis"])
    (step,) = read_explanation("Why", [entry])[0].steps
    assert (step.focus, step.hide) == (("f",), ())


# ------------------- Names -------------------


@pytest.mark.parametrize(
    ("name", "kind"),
    [("AB", "Segment"), ("BA", "Segment"), ("A-B", "Segment"), ("ABC", "Triangle"), ("CBA", "Triangle"), ("f(x)", "F")],
)
def test_objects_are_found_by_what_people_call_them(canvas: Canvas, name: str, kind: str) -> None:
    found = objects_named(drawables(canvas), name)
    assert len(found) == 1 and found[0].get_class_name().startswith(kind)


@pytest.mark.parametrize("name", ["", "a", "abc", "AC B", "g(x)", "f(y)"])
def test_other_names_find_nothing(canvas: Canvas, name: str) -> None:
    assert objects_named(drawables(canvas), name) == []


# ------------------- Places and values -------------------


@pytest.mark.parametrize(
    ("text", "x", "y"), [("(2, 3)", 2, 3), ("-1.5,.5", -1.5, 0.5), ("( −2 ; 1e2 )", -2, 100), ("B", 4, 0)]
)
def test_places(canvas: Canvas, text: str, x: float, y: float) -> None:
    place = read_place(text, drawables(canvas))
    assert (place.x, place.y) == (x, y)
    assert (place.point is not None) == (text == "B")


@pytest.mark.parametrize(
    ("text", "why"),
    [("Q", "is not a point on the canvas"), ("f", "is a function, not a point"), ("(a, 2)", "plain numbers")],
)
def test_what_is_no_place(canvas: Canvas, text: str, why: str) -> None:
    with pytest.raises(ValueError, match=why):
        read_place(text, drawables(canvas))


@pytest.mark.parametrize(
    ("value", "text"),
    [(5.0, "= 5"), (2.5, "= 2.5"), (math.sqrt(2), "≈ 1.41"), (0.01234, "≈ 0.0123"), (100.0, "= 100"), (0.0, "= 0")],
)
def test_a_measured_value_says_whether_it_is_rounded(value: float, text: str) -> None:
    assert value_text(value) == text


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("", "≈ 53.13°"),
        ("α", "α ≈ 53.13°"),
        ("α =", "α ≈ 53.13°"),
        ("α ≈ 53°", "α ≈ 53.13°"),
        ("53.1°", "≈ 53.13°"),
        ("α = ?", "α = ?"),
        ("∠C 53º", "∠C ≈ 53.13°"),
        ("angle BAC: 53°", "angle BAC ≈ 53.13°"),
        ("angle 1", "angle 1 ≈ 53.13°"),
        ("1", "∠1 ≈ 53.13°"),
        ("central angle (53°)", "central angle ≈ 53.13°"),
        ("α ≈ 53,1°", "α ≈ 53.13°"),
        ("α = ?°", "α = ?°"),
        ("rotation -53°", "rotation -53°"),
        ("tan α = 4/3", "tan α = 4/3"),
        ("tan α = 1.33", "tan α = 1.33"),
        ("α + β + γ = 180°", "α + β + γ = 180°"),
        ("180° - 2α", "180° - 2α"),
        ("α = β", "α = β ≈ 53.13°"),
        ("2α", "2α ≈ 53.13°"),
        ("60 Grad", "60 Grad"),
        ("α > β", "α > β"),
    ],
)
def test_the_value_is_added_to_the_text(text: str, shown: str) -> None:
    assert angle_text(text, 53.130102) == shown


@pytest.mark.parametrize("text", ["α = 60°", "53.2", "α = -54", "∠C 80°", "C: 80°", "angle BAC 80°", "53,2"])
def test_a_text_with_another_value_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="measures 53.13°"):
        angle_text(text, 53.130102)


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("a²", "a²"),
        ("a² = 9", "a² = 9"),
        ("x² = 3", "x² = 3"),
        ("c² = 9 + 16", "c² = 9 + 16"),
        ("2r", "2r = 3"),
        ("side 1", "side 1 = 3"),
        ("AB: 3", "AB = 3"),
        ("AB = 3 cm", "AB = 3 cm"),
        ("height 3 m", "height = 3 m"),
        ("3cm", "3cm"),
        ("radius 3", "radius = 3"),
        ("a = ? cm", "a = ? cm"),
        ("a squared", "a squared"),
        ("a² = 9 cm²", "a² = 9 cm²"),
        ("OP > r", "OP > r"),
        ("DC ∥ AB", "DC ∥ AB"),
        ("c < a + b", "c < a + b"),
        ("Δy = -3", "Δy = -3"),
        ("sin 30°", "sin 30°"),
        ("cos θ", "cos θ"),
        ("Δx", "Δx = 3"),
        ("OA = OB", "OA = OB = 3"),
        ("AB/2", "AB/2 = 3"),
        ("3 meters", "3 meters"),
        ("a² + b² = 25", "a² + b² = 25"),
        ("y₂ - y₁", "y₂ - y₁"),
        ("1:2", "1:2"),
        ("cos120°", "cos120°"),
    ],
)
def test_the_length_is_added_to_the_text(text: str, shown: str) -> None:
    assert length_text(text, 3.0, Place(0, 0), Place(3, 0)) == shown


def test_no_positive_value_for_what_is_negative_there() -> None:
    top, below = Place(2, 0), Place(2, -1)
    assert length_text("f(2)", 1.0, top, below) == "f(2)"
    assert length_text("f(2) = -1", 1.0, top, below) == "f(2) = -1"
    assert length_text("Δy", 1.0, top, below) == "Δy"
    assert length_text("y", 1.0, top, below) == "y"
    for text in ("rise", "dy", "v_y", "v₂", "vertical component"):
        assert length_text(text, 1.0, top, below) == text
    assert length_text("b", 3.0, Place(0, 0), Place(0, -3)) == "b", "where a line meets the y-axis"
    assert length_text("b", 3.0, Place(1, 0), Place(1, -3)) == "b = 3", "a side"
    assert length_text("d", 1.0, top, below) == "d = 1"


@pytest.mark.parametrize("text", ["a² = 10", "a² = 10 cm²", "Δy = -4", "c = 6 cm", "length 6 cm", "AB: 6"])
def test_a_text_with_another_length_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="measures 3;"):
        length_text(text, 3.0, Place(0, 0), Place(3, 0))


# ------------------- Marks on a drawing -------------------


def test_a_right_angle_is_a_square_corner(canvas: Canvas) -> None:
    shape = shape_of(mark("angle", "B", "A", "C"), drawables(canvas))
    assert shape.is_square and shape.text == "90°"
    assert shape.measured == "angle B, A, C = 90°"


def test_a_square_corner_does_not_give_an_open_answer_away(canvas: Canvas) -> None:
    shape = shape_of(mark("angle", "B", "A", "C", text="?"), drawables(canvas))
    assert not shape.is_square and shape.text == "?"
    assert shape.measured, "the model is told"


def test_a_length_between_a_point_and_a_place(canvas: Canvas) -> None:
    assert shape_of(mark("length", "B", "(0, 3)", text="c"), drawables(canvas)).text == "c = 5"


def test_a_mark_between_one_place_and_itself_is_refused(canvas: Canvas) -> None:
    for kind, at in (("length", ("A", "(0, 0)")), ("arrow", ("B", "B")), ("angle", ("A", "A", "B"))):
        with pytest.raises(ValueError, match="are the same"):
            shape_of(mark(kind, *at), drawables(canvas))


def test_marked_objects_are_known(canvas: Canvas) -> None:
    objects = drawables(canvas)
    outlined = shape_of(mark("highlight", "ABC", "f"), objects)
    assert [drawable.name for drawable in outlined.objects_marked()] == ["ABC", "f"]
    pointed_at = shape_of(mark("arrow", "(1, 1)", "B"), objects)
    assert [drawable.name for drawable in pointed_at.objects_marked()] == ["B"]


def test_a_highlight_takes_places_too(canvas: Canvas) -> None:
    shape = shape_of(mark("highlight", "f", "(2, 4)"), drawables(canvas))
    assert [drawable.name for drawable in shape.objects] == ["f"]
    assert [(place.x, place.y) for place in shape.places] == [(2, 4)]
    assert layout().lay_out(MarkShape("highlight", "blue", "here", shape.places)).rings == [(220, 160)]


def test_a_mark_that_cannot_be_drawn_is_left_out(canvas: Canvas) -> None:
    step = Step("x", marks=(mark("label", "Q", text="q"), mark("label", "A", text="a")))
    assert [shape.text for shape in shapes_of(step, drawables(canvas))] == ["a"]


# ------------------- The whole explanation against the drawing -------------------


def check(canvas: Canvas, *steps: Step) -> List[str]:
    problems: List[str] = problems_with(Explanation("Why", steps), drawables(canvas))
    return problems


def test_an_explanation_that_fits(canvas: Canvas) -> None:
    steps = (Step("x", focus=("ABC",), marks=(mark("length", "B", "C"),)), Step("y", hide=("f",)))
    assert check(canvas, *steps) == []
    assert measured_values(Explanation("Why", steps), drawables(canvas)) == ["step 1: length B, C = 5"]


def test_unknown_names_come_with_the_names_there_are(canvas: Canvas) -> None:
    problems = check(canvas, Step("x", focus=("PQ",)), Step("y", marks=(mark("highlight", "g"),)))
    assert problems[0] == "step 1: 'PQ' is not on the canvas"
    assert problems[1] == "step 2, mark 1 (highlight): 'g' is not on the canvas"
    assert problems[2].startswith("on the canvas are ") and "ABC" in problems[2]


def test_a_step_may_not_hide_what_it_is_about(canvas: Canvas) -> None:
    assert "hides what it highlights" in check(canvas, Step("x", hide=("f",), marks=(mark("highlight", "f"),)))[0]
    assert "nothing in focus can be seen" in check(canvas, Step("x", focus=("f",), hide=("f",)))[0]


# ------------------- In pixels -------------------


def layout(**options: Any) -> MarkLayout:
    """Ten pixels for a unit, the origin at (200, 200), and texts of 8 pixels a character."""

    def to_screen(x: float, y: float) -> Tuple[float, float]:
        return 200 + 10 * x, 200 - 10 * y

    return MarkLayout(to_screen, SIGHT, (200, 200), lambda text: 8.0 * len(text), lambda _curve: [], **options)


def test_an_arrow_ends_at_the_place_it_points_at() -> None:
    arrow = layout().lay_out(MarkShape("arrow", "blue", "", (Place(-10, 0), Place(10, 0))))
    assert arrow.lines[0][0] == (100, 200)
    assert arrow.heads[0][0] == pytest.approx((298, 200))


@pytest.mark.parametrize("tip", [Place(18, 18), Place(-18, 18), Place(18, -18), Place(-18, -18), Place(0, 0)])
def test_an_arrow_to_one_place_comes_from_inside_the_view(tip: Place) -> None:
    arrow = layout().lay_out(MarkShape("arrow", "blue", "here", (tip,)))
    x, y = arrow.lines[0][0]
    assert 0 < x < 400 and 0 < y < 400


def test_angles_over_each_other_get_arcs_of_their_own() -> None:
    marks = layout()
    whole = marks.lay_out(MarkShape("angle", "blue", "", (Place(15, 0), Place(0, 0), Place(0, 15))))
    half = marks.lay_out(MarkShape("angle", "red", "", (Place(15, 0), Place(0, 0), Place(15, 15))))
    beside = marks.lay_out(MarkShape("angle", "green", "", (Place(-15, 0), Place(0, 0), Place(0, -15))))
    assert half.arcs[0][1] > whole.arcs[0][1] == beside.arcs[0][1]


def test_the_arc_lies_in_the_angle() -> None:
    drawing = layout().lay_out(MarkShape("angle", "blue", "α", (Place(0, 15), Place(0, 0), Place(-15, 0))))
    _, _, start, end = drawing.arcs[0]
    middle = (start + end) / 2
    assert math.cos(middle) < 0 and math.sin(middle) < 0, "to the upper left on the screen"
    assert end - start == pytest.approx(math.pi / 2)
    assert drawing.spots[0][0] < 200 and drawing.spots[0][1] < 200


def test_an_angle_draws_the_sides_that_cannot_be_seen() -> None:
    shape = MarkShape("angle", "blue", "", (Place(5, 0), Place(0, 0), Place(0, 5)))
    assert layout().lay_out(shape).arms == [((200, 200), (250, 200)), ((200, 200), (200, 150))]
    on_the_axis = layout(is_bright_at=lambda _x, y: y == 0)
    assert on_the_axis.lay_out(shape).arms == [((200, 200), (200, 150))]


def test_the_text_of_a_side_stands_outside() -> None:
    drawing = layout().lay_out(MarkShape("length", "blue", "c = 5", (Place(-5, 8), Place(5, 8))))
    assert drawing.spots[0][1] < 120, "above a side that is above the middle"


def test_a_label_goes_beside_what_is_drawn_at_its_place() -> None:
    free = layout().lay_out(MarkShape("label", "blue", "9", (Place(1, 1),)))
    assert free.spots[0] == (210, 190) and not free.dots
    on_a_curve = layout(is_drawn_at=lambda _x, _y: True).lay_out(MarkShape("label", "blue", "9", (Place(1, 1),)))
    assert on_a_curve.dots == [(210, 190)]
    assert all(math.dist(spot, (210, 190)) > 13 for spot in on_a_curve.spots)


@pytest.mark.parametrize(
    ("x", "y", "is_drawn"),
    [
        (2, 0, True),  # the side AB
        (5, 0, False),  # beyond it
        (0, 3, True),  # the point C
        (12, 10, True),  # the circle
        (10, 10, True),  # its center is a point
        (11, 10, False),
        (3, 9, True),  # the parabola
        (3.1, 9, True),  # it is steep there, so this is still near
        (-3, 6, False),
    ],
)
def test_what_is_drawn_at_a_place(canvas: Canvas, x: float, y: float, is_drawn: bool) -> None:
    assert is_drawn_at(drawables(canvas), x, y, lambda x, y: (20 * x, -20 * y)) is is_drawn


def test_places_on_curves_given_by_equations(canvas: Canvas) -> None:
    tools = FunctionRegistry.get_available_functions(canvas, MagicMock())
    tools["draw_implicit_curve"](equation="x^2 + y^2 = 49")
    tools["shade_inequality"](inequality="y > x")
    of_kind = {drawable.get_class_name(): drawable for drawable in drawables(canvas)}
    curve, region = of_kind["ImplicitCurve"], of_kind["InequalityColoredArea"]
    on_the_curve = places_of_relation(curve, (-10, 10, -10, 10))
    assert len(on_the_curve) > 20
    assert all(abs(math.hypot(x, y) - 7) < 0.1 for x, y in on_the_curve)
    assert all(y > x for x, y in places_of_relation(region, (-10, 10, -10, 10)))


def test_texts_keep_clear_of_names_and_each_other() -> None:
    one = MarkDrawing("blue", text="first", spots=[(100, 100), (100, 200)])
    other = MarkDrawing("red", text="second", spots=[(100, 100), (100, 200), (100, 300)])
    name = text_box((100, 200), 20)
    assert [spot for _, spot in place_texts([one, other], [name], SIGHT, lambda _text: 40.0)] == [
        (100, 100),
        (100, 300),
    ]


def test_a_text_stays_in_sight() -> None:
    drawing = MarkDrawing("blue", text="at the edge", spots=[(395, -10)])
    ((_, (x, y)),) = place_texts([drawing], [], SIGHT, lambda _text: 80.0)
    left, right, top, bottom = text_box((x, y), 80)
    assert left >= 0 and right <= 400 and top >= 0 and bottom <= 400


@pytest.mark.parametrize("size", [2.0, 3.0, 4.0, 8.0])
def test_the_sizes_of_a_small_triangle_stand_at_their_own_corners(size: float) -> None:
    corners = [Place(0, 0), Place(size, 0), Place(size / 3, 0.7 * size)]
    view = layout(is_drawn_at=lambda _x, _y: True, is_bright_at=lambda _x, _y: True)
    drawings = [
        view.lay_out(MarkShape("angle", "blue", "≈ 63.43°", (corners[i - 1], corners[i], corners[(i + 1) % 3])))
        for i in range(3)
    ]
    pixels = [(200 + 10 * corner.x, 200 - 10 * corner.y) for corner in corners]
    for own, (_, spot) in enumerate(place_texts(drawings, [], SIGHT, lambda _text: 62.0)):
        distances = [math.dist(spot, pixel) for pixel in pixels]
        assert min(distances) == distances[own]


def spot_of_angle(first: Place, corner: Place, last: Place, *lines: Any) -> Tuple[float, float]:
    """Where the size of an angle at (200, 200) stands, with the far ends of the lines that leave the corner."""
    view = layout(
        is_drawn_at=lambda _x, _y: True, is_bright_at=lambda _x, _y: True, lines_from=lambda _x, _y: list(lines)
    )
    drawing = view.lay_out(MarkShape("angle", "blue", "≈ 63.43°", (first, corner, last)))
    ((_, spot),) = place_texts([drawing], [], SIGHT, lambda _text: 62.0)
    return float(spot[0]), float(spot[1])


def test_the_size_of_a_straight_angle_stands_on_the_side_of_its_arc() -> None:
    arms = ((8, 0), (-8, 0))
    _, y = spot_of_angle(Place(8, 0), Place(0, 0), Place(-8, 0), *arms)
    drawing = layout().lay_out(MarkShape("angle", "blue", "180°", (Place(8, 0), Place(0, 0), Place(-8, 0))))
    ((_, _, start, end),) = drawing.arcs
    assert (y - 200) * math.sin((start + end) / 2) > 0


def test_a_size_does_not_go_to_the_angle_next_to_its_own() -> None:
    """Between the medians of a triangle: the corner is inside the figure, and other lines leave it."""
    arms = ((-4, -2), (4, -2))
    x, y = spot_of_angle(Place(*arms[0]), Place(0, 0), Place(*arms[1]), *arms)
    assert y < 200, "outside of a corner that is open"
    x, y = spot_of_angle(Place(*arms[0]), Place(0, 0), Place(*arms[1]), *arms, (0, 4))
    assert y > 200


def test_lines_from_a_place(canvas: Canvas) -> None:
    objects = drawables(canvas)
    assert sorted(lines_from(objects, 0, 0)) == [(0, 3), (4, 0)]
    assert sorted(lines_from(objects, 1, 0)) == [(0, 0), (4, 0)], "in the middle of AB"
    assert lines_from(objects, 1, 1) == []
