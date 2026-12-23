from __future__ import annotations

import unittest

from drawables.point import Point
from drawables.ellipse import Ellipse
from managers.drawables_container import DrawablesContainer
from managers.ellipse_manager import EllipseManager
from managers.point_lookup import FoundPoint
from .simple_mock import SimpleMock


class TestEllipseManager(unittest.TestCase):
    def setUp(self) -> None:
        self.canvas = SimpleMock(
            name="CanvasMock",
            draw_enabled=True,
            draw=SimpleMock(),
            undo_redo_manager=SimpleMock(
                name="UndoRedoMock",
                archive=SimpleMock(),
            ),
        )

        self.drawables = DrawablesContainer()
        self.name_generator = SimpleMock(name="NameGeneratorMock")
        self.point_manager = SimpleMock(name="PointManagerMock")
        self.drawable_manager = SimpleMock(
            name="DrawableManagerMock",
            polygon_manager=SimpleMock(create_triangles_from_segments=SimpleMock()),
        )
        self.dependency_manager = SimpleMock(
            name="DependencyManagerMock",
            remove_drawable=SimpleMock(),
        )

        self.ellipse_manager = EllipseManager(
            canvas=self.canvas,
            drawables_container=self.drawables,
            name_generator=self.name_generator,
            dependency_manager=self.dependency_manager,
            point_manager=self.point_manager,
            drawable_manager=self.drawable_manager,
        )

    def _add_ellipse(self, name: str = "EllipseA", color: str = "#111111") -> Ellipse:
        center = Point(0.0, 0.0, name="A")
        ellipse = Ellipse(center, radius_x=4.0, radius_y=2.0, rotation_angle=10.0, color=color)
        ellipse.name = name
        self.drawables.add(ellipse)
        return ellipse

    def _allow_solitary(self, ellipse: Ellipse) -> None:
        def get_parents(obj):
            if obj is ellipse:
                return {ellipse.center}
            if obj is ellipse.center:
                return {ellipse}
            return set()

        self.dependency_manager.get_parents = get_parents
        self.dependency_manager.get_children = lambda obj: set()

    def test_update_ellipse_changes_all_fields(self) -> None:
        ellipse = self._add_ellipse()
        self._allow_solitary(ellipse)

        result = self.ellipse_manager.update_ellipse(
            "EllipseA",
            new_color="#ffaa00",
            new_radius_x=6.0,
            new_radius_y=3.0,
            new_rotation_angle=35.0,
            new_center_x=5.0,
            new_center_y=-2.0,
        )

        self.assertTrue(result)
        self.assertEqual(ellipse.color, "#ffaa00")
        self.assertEqual(ellipse.radius_x, 6.0)
        self.assertEqual(ellipse.radius_y, 3.0)
        self.assertEqual(ellipse.rotation_angle, 35.0 % 360)
        self.assertEqual(ellipse.center.x, 5.0)
        self.assertEqual(ellipse.center.y, -2.0)
        self.canvas.undo_redo_manager.archive.assert_called_once()
        self.canvas.draw.assert_called_once()

    def test_update_ellipse_requires_existing(self) -> None:
        with self.assertRaises(ValueError):
            self.ellipse_manager.update_ellipse("missing", new_color="#ff00ff")

    def test_update_ellipse_requires_complete_center_pair(self) -> None:
        ellipse = self._add_ellipse()
        self._allow_solitary(ellipse)

        with self.assertRaises(ValueError):
            self.ellipse_manager.update_ellipse("EllipseA", new_center_x=1.0)

    def test_update_ellipse_rejects_negative_radius(self) -> None:
        ellipse = self._add_ellipse()
        self._allow_solitary(ellipse)

        with self.assertRaises(ValueError):
            self.ellipse_manager.update_ellipse("EllipseA", new_radius_x=-1.0)

    def test_update_ellipse_rejects_center_with_other_parent(self) -> None:
        ellipse = self._add_ellipse()

        other_parent = object()
        self.dependency_manager.get_parents = lambda obj: {ellipse, other_parent} if obj is ellipse.center else set()
        self.dependency_manager.get_children = lambda obj: set()

        with self.assertRaises(ValueError) as context:
            self.ellipse_manager.update_ellipse("EllipseA", new_center_x=2.0, new_center_y=3.0)
        message = str(context.exception)
        self.assertIn("cannot move its center", message)
        offset = (2.0 - ellipse.center.x, 3.0 - ellipse.center.y)
        self.assertIn(f"use translate_object with name '{ellipse.center.name}', x_offset {offset[0]:.12g}", message)

    def test_update_ellipse_rejects_when_not_solitary(self) -> None:
        ellipse = self._add_ellipse()

        other_parent = object()
        self.dependency_manager.get_parents = lambda obj: {other_parent} if obj is ellipse else set()
        self.dependency_manager.get_children = lambda obj: set()

        with self.assertRaises(ValueError) as context:
            self.ellipse_manager.update_ellipse("EllipseA", new_radius_x=5.0)
        # No working alternative for a radius: no move hint.
        self.assertNotIn("translate_object", str(context.exception))

    def test_delete_ellipse_removes_dependency_entry(self) -> None:
        ellipse = self._add_ellipse(name="EllipseA")

        removed = self.ellipse_manager.delete_ellipse("EllipseA")

        self.assertTrue(removed)
        self.dependency_manager.remove_drawable.assert_called_once_with(ellipse)


class TestEllipseReuseMatching(unittest.TestCase):
    """create_ellipse reuses an existing ellipse only when its orientation matches too."""

    def setUp(self) -> None:
        self.canvas = SimpleMock(
            name="CanvasMock",
            draw_enabled=False,
            draw=SimpleMock(),
            undo_redo_manager=SimpleMock(name="UndoRedoMock", archive=SimpleMock()),
        )
        self.drawables = DrawablesContainer()
        self.center = Point(0.0, 0.0, name="A")
        self.ellipse_manager = EllipseManager(
            canvas=self.canvas,
            drawables_container=self.drawables,
            name_generator=SimpleMock(name="NameGeneratorMock", split_point_names=lambda name, n: ["A"]),
            dependency_manager=SimpleMock(
                name="DependencyManagerMock",
                analyze_drawable_for_dependencies=SimpleMock(),
            ),
            point_manager=SimpleMock(name="PointManagerMock", find_center=lambda *args: FoundPoint(self.center, False)),
            drawable_manager=SimpleMock(name="DrawableManagerMock"),
        )

    def _create(self, radius_x: float, radius_y: float, rotation_angle: float) -> Ellipse:
        return self.ellipse_manager.create_ellipse(0.0, 0.0, radius_x, radius_y, rotation_angle, extra_graphics=False)

    def test_same_centre_radii_and_rotation_reuses(self) -> None:
        first = self._create(4.0, 2.0, 30.0)
        second = self._create(4.0, 2.0, 30.0)

        self.assertIs(first, second)
        self.assertEqual(len(self.drawables.Ellipses), 1)

    def test_different_rotation_creates_new_ellipse(self) -> None:
        first = self._create(4.0, 2.0, 0.0)
        second = self._create(4.0, 2.0, 45.0)

        self.assertIsNot(first, second)
        self.assertEqual(second.rotation_angle, 45.0)
        self.assertEqual(len(self.drawables.Ellipses), 2)

    def test_rotation_differing_by_half_turn_reuses(self) -> None:
        first = self._create(4.0, 2.0, 20.0)

        self.assertIs(self._create(4.0, 2.0, 200.0), first)
        self.assertIs(self._create(4.0, 2.0, -160.0), first)
        self.assertEqual(len(self.drawables.Ellipses), 1)

    def test_rotation_near_half_turn_boundary_reuses(self) -> None:
        first = self._create(4.0, 2.0, 179.9999999)

        self.assertIs(self._create(4.0, 2.0, 0.0), first)

    def test_equal_radii_ignore_rotation(self) -> None:
        first = self._create(3.0, 3.0, 0.0)

        self.assertIs(self._create(3.0, 3.0, 73.0), first)
        self.assertEqual(len(self.drawables.Ellipses), 1)

    def test_get_ellipse_without_rotation_matches_any_orientation(self) -> None:
        first = self._create(4.0, 2.0, 30.0)

        self.assertIs(self.ellipse_manager.get_ellipse(0.0, 0.0, 4.0, 2.0), first)
        self.assertIsNone(self.ellipse_manager.get_ellipse(0.0, 0.0, 4.0, 2.0, 60.0))

    def test_swapped_radii_turned_a_quarter_turn_reuse(self) -> None:
        first = self._create(4.0, 2.0, 30.0)

        self.assertIs(self._create(2.0, 4.0, 120.0), first)
        self.assertIs(self._create(2.0, 4.0, -60.0), first)
        self.assertEqual(len(self.drawables.Ellipses), 1)
        self.assertIsNotNone(self._create(2.0, 4.0, 30.0))
        self.assertEqual(len(self.drawables.Ellipses), 2)

    def test_radii_rounded_differently_reuse(self) -> None:
        first = self._create(0.1 + 0.2, 2.0, 0.0)

        self.assertIs(self._create(0.3, 2.0, 0.0), first)

    def test_non_positive_radius_raises_before_archiving(self) -> None:
        for radius_x, radius_y in ((0.0, 2.0), (4.0, -1.0), (float("nan"), 2.0)):
            with self.subTest(radius_x=radius_x, radius_y=radius_y):
                with self.assertRaises(ValueError):
                    self._create(radius_x, radius_y, 0.0)
        self.canvas.undo_redo_manager.archive.assert_not_called()
        self.assertEqual(len(self.drawables.Ellipses), 0)


class TestEllipseScaleAtRightAngles(unittest.TestCase):
    """Non-uniform scaling works on an ellipse whose axes run along x and y, at any multiple of 90 degrees."""

    def test_quarter_turn_swaps_which_radius_each_factor_scales(self) -> None:
        ellipse = Ellipse(Point(2.0, 1.0, name="H"), radius_x=4.0, radius_y=1.0, rotation_angle=90.0)

        ellipse.scale(2.0, 3.0, 0.0, 0.0)

        self.assertEqual((ellipse.radius_x, ellipse.radius_y), (12.0, 2.0))
        self.assertEqual((ellipse.center.x, ellipse.center.y), (4.0, 3.0))

    def test_rounding_noise_in_the_rotation_is_tolerated(self) -> None:
        for rotation in (-1e-12, 360 - 1e-12, 180.0, 270 + 1e-13):
            with self.subTest(rotation=rotation):
                ellipse = Ellipse(Point(0.0, 0.0, name="E"), radius_x=4.0, radius_y=1.0, rotation_angle=rotation)
                ellipse.scale(2.0, 3.0, 0.0, 0.0)
                self.assertIn(ellipse.axis_alignment(), (0.0, 90.0))

    def test_other_rotations_are_refused(self) -> None:
        ellipse = Ellipse(Point(0.0, 0.0, name="E"), radius_x=4.0, radius_y=1.0, rotation_angle=30.0)

        with self.assertRaises(ValueError):
            ellipse.scale(2.0, 3.0, 0.0, 0.0)


if __name__ == "__main__":
    unittest.main()
