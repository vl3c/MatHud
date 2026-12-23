"""Random drawing sessions that keep pushing points onto the same spot.

After every step the drawing must be consistent (figures stand on points and segments of the
canvas), an undo snapshot must give it back unchanged, and so must a save and a load.
"""

from __future__ import annotations

import contextlib
import io
import json
import random
import types
from typing import Any, Callable, Dict, List, Tuple

import pytest

from server_tests import client_renderer  # noqa: F401  (installs the browser stub)

import browser  # noqa: E402

if not hasattr(browser, "ajax"):
    browser.ajax = types.SimpleNamespace()

from view.canvas import Canvas  # noqa: E402
from workspace.workspace_manager import WorkspaceManager  # noqa: E402

STEPS = 25
COORDINATES = (-2, -1, 0, 1, 2, 1 / 3, 2 / 3)


def _saved(canvas: Canvas) -> Dict[str, Any]:
    state: Dict[str, Any] = json.loads(json.dumps(WorkspaceManager(canvas).snapshot_canvas_state()))
    return state


def _contents(state: Dict[str, Any]) -> Dict[str, List[str]]:
    return {
        bucket: sorted(json.dumps(item, sort_keys=True) for item in items)
        for bucket, items in state.items()
        if isinstance(items, list) and items
    }


class DrawingSession:
    def __init__(self, seed: int) -> None:
        self.random = random.Random(seed)
        self.canvas = Canvas(500, 500, draw_enabled=False)
        self.managers = self.canvas.drawable_manager
        self.steps: List[str] = []

    def _place(self) -> Tuple[float, float]:
        return self.random.choice(COORDINATES), self.random.choice(COORDINATES)

    def step(self) -> None:
        """One random action; an action the tools refuse leaves the drawing as it was."""
        action = self.random.choice(
            (
                self.create_figure,
                self.create_figure,
                self.create_figure,
                self.create_figure,
                self.move_a_point_onto_another,
                self.move_a_point_onto_another,
                self.delete_something,
                self.translate_something,
            )
        )
        with contextlib.suppress(ValueError), contextlib.redirect_stdout(io.StringIO()):
            action()

    def create_figure(self) -> None:
        a, b, c, d = (self._place() for _ in range(4))
        managers = self.managers
        creators: Dict[str, Callable[[], Any]] = {
            "point": lambda: managers.point_manager.create_point(*a),
            "segment": lambda: managers.segment_manager.create_segment(*a, *b),
            "vector": lambda: managers.vector_manager.create_vector(*a, *b) if a != b else None,
            "triangle": lambda: managers.polygon_manager.create_polygon([a, b, c]),
            "quadrilateral": lambda: managers.polygon_manager.create_polygon([a, b, c, d]),
            "circle": lambda: managers.circle_manager.create_circle(*a, 1),
            "ellipse": lambda: managers.ellipse_manager.create_ellipse(*a, 2, 1),
            "angle": lambda: managers.angle_manager.create_angle(*a, *b, *c),
        }
        kind = self.random.choice(sorted(creators))
        self.steps.append(f"create {kind} {a} {b} {c} {d}")
        creators[kind]()

    def move_a_point_onto_another(self) -> None:
        points = self.managers.drawables.Points
        if len(points) > 1:
            moved, target = self.random.sample(points, 2)
            self.steps.append(f"move {moved.name} onto {target.name}")
            moved.x, moved.y = target.x, target.y

    def delete_something(self) -> None:
        candidates = [*self.managers.drawables.Points, *self.managers.drawables.Segments]
        if candidates:
            name = self.random.choice(candidates).name
            self.steps.append(f"delete {name}")
            if not self.managers.point_manager.delete_point_by_name(name):
                self.managers.segment_manager.delete_segment_by_name(name)

    def translate_something(self) -> None:
        drawables = self.managers.get_drawables()
        if drawables:
            name = self.random.choice(drawables).name
            self.steps.append(f"translate {name}")
            self.canvas.transformations_manager.translate_object(name, 1, 0)

    def check(self) -> None:
        self._check_references()
        before = _saved(self.canvas)
        self.canvas.undo_redo_manager.archive()
        self.canvas.undo_redo_manager.undo()
        assert _contents(_saved(self.canvas)) == _contents(before), ("undo", self.steps)
        with contextlib.redirect_stdout(io.StringIO()):
            problems = WorkspaceManager(self.canvas).restore_canvas_state(before)
        assert problems == [], self.steps
        assert _contents(_saved(self.canvas)) == _contents(before), ("reload", self.steps)

    def _check_references(self) -> None:
        drawables = self.managers.drawables
        points = {id(point) for point in drawables.Points}
        segments = {id(segment) for segment in drawables.Segments}
        for segment in drawables.Segments:
            assert {id(segment.point1), id(segment.point2)} <= points, (segment.name, self.steps)
        for polygon in drawables.iter_polygons():
            assert {id(segment) for segment in polygon._segments} <= segments, (polygon.name, self.steps)


@pytest.mark.parametrize("first_seed", range(0, 60, 10))
def test_random_sessions_with_points_on_the_same_spot(first_seed: int) -> None:
    for seed in range(first_seed, first_seed + 10):
        session = DrawingSession(seed)
        for _ in range(STEPS):
            session.step()
            session.check()
