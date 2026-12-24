"""
MatHud Drawable Management System

Central orchestration hub for all drawable objects in the mathematical visualization system.
Coordinates specialized managers for each drawable type and handles object lifecycle management.

Core Architecture:
    - Specialized Managers: One manager per type, called directly (drawable_manager.point_manager...)
    - Dependency Tracking: Maintains hierarchical relationships between geometric objects
    - Container Management: Organizes drawables by type with efficient access patterns
    - Name Generation: Automatic naming system for drawable objects

Manager Hierarchy:
    - PointManager: Point creation, retrieval, and deletion operations
    - SegmentManager: Line segment operations with endpoint validation
    - VectorManager: Vector operations with origin and tip management
    - CircleManager: Circle operations with center and radius validation
    - EllipseManager: Ellipse operations with center, radii, and rotation
    - AngleManager: Angle operations with vertex and arm management
    - FunctionManager: Mathematical function plotting and analysis
    - ColoredAreaManager: Bounded area creation with function/segment boundaries

Dependency System:
    - DrawableDependencyManager: Tracks parent-child relationships between objects
    - Propagates changes through dependency chains (e.g., moving a point updates dependent segments)
    - Handles cascading deletions while preserving object integrity

Storage Organization:
    - DrawablesContainer: Type-based storage with property access patterns
    - Layered rendering support (colored areas behind geometric objects)
    - State serialization for undo/redo functionality

Integration Points:
    - Canvas drawing system for visual representation
    - UndoRedoManager for state persistence
    - TransformationsManager for geometric transformations
    - Mathematical computation engine for geometric analysis
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, List, Optional, cast

from managers.point_manager import PointManager
from managers.segment_manager import SegmentManager
from managers.vector_manager import VectorManager
from managers.function_manager import FunctionManager
from managers.piecewise_function_manager import PiecewiseFunctionManager
from managers.parametric_function_manager import ParametricFunctionManager
from managers.polar_function_manager import PolarFunctionManager
from managers.implicit_curve_manager import ImplicitCurveManager
from managers.circle_manager import CircleManager
from managers.ellipse_manager import EllipseManager
from managers.polygon_manager import PolygonManager
from managers.colored_area_manager import ColoredAreaManager
from name_generator.drawable import DrawableNameGenerator
from managers.drawable_dependency_manager import DrawableDependencyManager
from managers.drawables_container import DrawablesContainer
from managers.angle_manager import AngleManager
from managers.label_manager import LabelManager
from managers.locus_manager import LocusManager
from managers.arc_manager import ArcManager
from managers.graph_manager import GraphManager
from managers.data_plot_manager import DataPlotManager
from managers.sequence_plot_manager import SequencePlotManager
from managers.statistics_manager import StatisticsManager
from managers.bar_manager import BarManager
from managers.tangent_manager import TangentManager
from managers.construction_follower import ConstructionFollower
from managers.construction_manager import ConstructionManager
from managers.curve_point_manager import CurvePointManager
from managers.dataset_manager import DatasetManager
from managers.intersection_manager import IntersectionManager
from managers.parameter_manager import ParameterManager

if TYPE_CHECKING:
    from view.canvas import Canvas
    from drawables.drawable import Drawable


class DrawableManager:
    """
    Manages drawable objects for a Canvas.

    This class coordinates specialized managers for each drawable type:
    - Points
    - Segments
    - Vectors
    - Functions
    - Circles
    - Ellipses
    - Rectangles
    - Colored Areas
    """

    def __init__(self, canvas: "Canvas") -> None:
        """
        Initialize the DrawableManager.

        Args:
            canvas: The Canvas object this manager is responsible for
        """
        self.canvas: "Canvas" = canvas
        self.name_generator: DrawableNameGenerator = DrawableNameGenerator(canvas)
        self.drawables: DrawablesContainer = DrawablesContainer()

        self.dependency_manager: DrawableDependencyManager = DrawableDependencyManager(drawable_manager=self)

        # Each manager gets this one to reach the others, which exist only once this constructor is
        # done: a manager's constructor must not use it
        self.point_manager: PointManager = PointManager(
            canvas, self.drawables, self.name_generator, self.dependency_manager, self
        )

        self.segment_manager: SegmentManager = SegmentManager(
            canvas, self.drawables, self.name_generator, self.dependency_manager, self.point_manager, self
        )

        self.vector_manager: VectorManager = VectorManager(
            canvas, self.drawables, self.name_generator, self.dependency_manager, self.point_manager, self
        )

        self.polygon_manager: PolygonManager = PolygonManager(
            canvas,
            self.drawables,
            self.name_generator,
            self.dependency_manager,
            self.point_manager,
            self.segment_manager,
            self,
        )

        self.function_manager: FunctionManager = FunctionManager(
            canvas, self.drawables, self.name_generator, self.dependency_manager, self
        )

        self.piecewise_function_manager: PiecewiseFunctionManager = PiecewiseFunctionManager(
            canvas, self.drawables, self.name_generator, self.dependency_manager, self
        )

        self.parametric_function_manager: ParametricFunctionManager = ParametricFunctionManager(
            canvas, self.drawables, self.name_generator, self.dependency_manager, self
        )

        self.polar_function_manager: PolarFunctionManager = PolarFunctionManager(
            canvas, self.drawables, self.name_generator, self.dependency_manager
        )

        self.implicit_curve_manager: ImplicitCurveManager = ImplicitCurveManager(
            canvas, self.drawables, self.dependency_manager
        )

        self.circle_manager: CircleManager = CircleManager(
            canvas, self.drawables, self.name_generator, self.dependency_manager, self.point_manager, self
        )

        self.ellipse_manager: EllipseManager = EllipseManager(
            canvas, self.drawables, self.name_generator, self.dependency_manager, self.point_manager, self
        )

        self.colored_area_manager: ColoredAreaManager = ColoredAreaManager(
            canvas, self.drawables, self.name_generator, self.dependency_manager, self
        )

        self.angle_manager: AngleManager = AngleManager(
            canvas,
            self.drawables,
            self.name_generator,
            self.dependency_manager,
            self.point_manager,
            self.segment_manager,
            self,
        )

        self.label_manager: LabelManager = LabelManager(
            canvas, self.drawables, self.name_generator, self.dependency_manager, self
        )

        self.bar_manager: BarManager = BarManager(
            canvas, self.drawables, self.name_generator, self.dependency_manager, self
        )

        self.arc_manager: ArcManager = ArcManager(
            canvas,
            self.drawables,
            self.name_generator,
            self.dependency_manager,
            self.point_manager,
            self,
        )

        self.graph_manager: GraphManager = GraphManager(
            canvas,
            self.drawables,
            self.name_generator,
            self.dependency_manager,
            self.point_manager,
            self.segment_manager,
            self.vector_manager,
            self,
        )

        self.statistics_manager: StatisticsManager = StatisticsManager(
            canvas,
            self.drawables,
            self.name_generator,
            self.dependency_manager,
            self.function_manager,
            self.colored_area_manager,
        )

        self.data_plot_manager: DataPlotManager = DataPlotManager(canvas, self.drawables, self.name_generator)
        self.sequence_plot_manager: SequencePlotManager = SequencePlotManager(
            canvas, self.drawables, self.name_generator
        )

        self.tangent_manager: TangentManager = TangentManager(
            canvas,
            self.drawables,
            self.segment_manager,
            self.name_generator,
            self.dependency_manager,
            self,
        )

        self.construction_manager: ConstructionManager = ConstructionManager(
            canvas,
            self.drawables,
            self.point_manager,
            self.segment_manager,
            self.angle_manager,
            self.name_generator,
            self.dependency_manager,
            self,
        )

        self.curve_point_manager: CurvePointManager = CurvePointManager(
            canvas, self.drawables, self.point_manager, self
        )

        self.intersection_manager: IntersectionManager = IntersectionManager(
            canvas,
            self.drawables,
            self.point_manager,
        )

        self.parameter_manager: ParameterManager = ParameterManager(canvas, self.drawables)

        self.dataset_manager: DatasetManager = DatasetManager(canvas, self.drawables)

        self.construction_follower: ConstructionFollower = ConstructionFollower(
            canvas, self.drawables, self.parameter_manager
        )

        self.locus_manager: LocusManager = LocusManager(canvas, self.drawables, self)

    # ------------------- General Drawable Methods -------------------

    def get_drawables(self) -> List["Drawable"]:
        """Get all drawables as a flat list, with colored areas first (behind other elements)"""
        return cast(List["Drawable"], self.drawables.get_all_with_layering())

    def get_renderable_drawables(self) -> List["Drawable"]:
        """Get only the drawables that should be rendered, preserving layering."""
        return cast(List["Drawable"], self.drawables.get_renderables_with_layering())

    # ------------------- Region-Capable Drawable Lookup -------------------

    def get_region_capable_drawable_by_name(self, name: str) -> Optional["Drawable"]:
        """Get a drawable that can be converted to a Region by its name.

        Searches polygons, circles, ellipses, arcs, and segments in sequence.
        Segments are treated as half-planes for region operations.

        Args:
            name: The name of the drawable to find

        Returns:
            The drawable if found, None otherwise
        """
        if not name:
            return None

        return self._first_region_capable_match(self._region_capable_lookup_chain(name))

    def _region_capable_lookup_chain(self, name: str) -> List[Callable[[], Optional["Drawable"]]]:
        return [
            lambda: cast(Optional["Drawable"], self.polygon_manager.get_polygon_by_name(name)),
            lambda: cast(Optional["Drawable"], self.circle_manager.get_circle_by_name(name)),
            lambda: cast(Optional["Drawable"], self.ellipse_manager.get_ellipse_by_name(name)),
            lambda: cast(Optional["Drawable"], self.arc_manager.get_circle_arc_by_name(name)),
            lambda: cast(Optional["Drawable"], self.segment_manager.get_segment_by_name(name)),
        ]

    def _first_region_capable_match(
        self,
        lookups: List[Callable[[], Optional["Drawable"]]],
    ) -> Optional["Drawable"]:
        for lookup in lookups:
            drawable = lookup()
            if drawable is not None:
                return drawable
        return None

    # ------------------- Construction Methods -------------------
