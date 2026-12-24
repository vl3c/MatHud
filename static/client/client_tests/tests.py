from __future__ import annotations

import unittest
import traceback
from typing import Any, Callable, Dict, List, Tuple, Type, cast

from browser import aio

from .test_canvas import TestCanvas, TestCanvasHelperMethods
from .test_cartesian import TestCartesian2Axis
from .test_circle import TestCircle
from .test_circle_arc import TestCircleArc
from .test_custom_drawable_names import TestCustomDrawableNames
from .test_delete_cascades import TestDeleteCascades
from .test_drawable_dependency_manager import TestDrawableDependencyManager
from .test_drawable_manager import TestDrawableManagerRegionLookup
from .test_drawable_name_generator import TestDrawableNameGenerator
from .test_drawables_container import TestDrawablesContainer
from .test_ellipse import TestEllipse
from .test_event_handler import TestCanvasEventHandlerTouch
from .test_chat_message_menu import TestChatMessageMenu
from .test_stale_geometry import TestStaleGeometry
from .test_throttle import TestThrottle
from .test_window_mocks import TestWindowMocks
from .test_expression_validator import TestExpressionValidator
from .test_expression_functions import TestExpressionFunctions
from .test_compiled_expression import TestCompiledExpression
from .test_expression_evaluator import TestExpressionEvaluatorZeroResults
from .test_function import TestFunction, TestFunctionUndefinedAt
from .test_functions_bounded_colored_area import TestFunctionsBoundedColoredArea
from .test_function_segment_bounded_colored_area import TestFunctionSegmentBoundedColoredArea
from .test_closed_shape_colored_area import TestClosedShapeColoredArea
from .test_linear_algebra_utils import TestLinearAlgebraUtils
from .test_linear_algebra_decompositions import (
    TestEigs,
    TestLup,
    TestQr,
    TestRrefExpression,
)
from .test_label import TestLabel
from .test_screen_offset_label_layout import TestScreenOffsetLabelLayout
from .test_bar_manager import TestBarManager
from .test_segments_bounded_colored_area import TestSegmentsBoundedColoredArea
from .test_function_calling import TestProcessFunctionCalls, TestProcessFunctionCallsPlotTools
from .test_mathjs_guard import TestMathjsGuard
from .test_math_functions import (
    TestMathFunctions,
    TestNumberTheory,
    TestSequencesAndSeries,
    TestSequencesAndSeriesEvaluate,
)
from .test_number_formatting import TestNumberFormatting
from .test_equation_solving import TestEquationSolving
from .test_inequality_solver import (
    TestInequalityHelpers,
    TestInequalitySolverSympy,
    TestInequalitySolverWithoutSympy,
)
from .test_relation_steps import TestRelationSteps
from .test_step_checker import TestStepCheckerHelpers, TestStepCheckerSympy, TestStepCheckerWithoutSympy
from .test_taylor import TestTaylorSympy, TestTaylorWithoutSympy
from .test_partial_fractions import TestPartialFractionsSympy, TestPartialFractionsWithoutSympy
from .test_closed_form_sums import TestClosedFormSumsSympy, TestClosedFormSumsWithoutSympy
from .test_cas_known_answers import TestCasKnownAnswers, TestCasSympyAnswers, TestCasWithoutSympy
from .test_periodicity_detection import TestPeriodicityDetection, TestPeriodicityEdgeCases
from .test_geometry_utils import TestGeometryUtils, TestConvexHull, TestPointInConvexHull
from .test_graph_layout import TestGraphLayout, TestGraphLayoutVisibility
from .test_graph_manager import TestGraphManager
from .test_graph_tools import TestGraphTools
from .test_graph_analyzer import (
    TestAnalyzeGraphShortestPath,
    TestAnalyzeGraphMST,
    TestAnalyzeGraphTopologicalSort,
    TestAnalyzeGraphBridges,
    TestAnalyzeGraphArticulationPoints,
    TestAnalyzeGraphEulerStatus,
    TestAnalyzeGraphBipartite,
    TestAnalyzeGraphBFSDFS,
    TestAnalyzeGraphTreeOperations,
    TestAnalyzeGraphTreeTransforms,
    TestAnalyzeGraphEdgeCases,
    TestAnalyzeGraphCompleteGraph,
    TestAnalyzeGraphGridGraph,
    TestAnalyzeGraphConvexHull,
    TestAnalyzeGraphPointInHull,
)
from .test_graph_utils import TestGraphUtils
from .test_statistics_distributions import TestDistributionNumericsInBrython, TestStatisticsDistributions
from .test_inference_tools import TestInferenceToolsInBrython
from .test_statistics_manager import TestDistributionsBeyondNormal, TestStatisticsManager
from .test_regression import TestRegressionCanvas
from .test_point_name_collisions import TestPointNameCollisions
from .test_path_elements import TestPathElements
from .test_intersections import TestIntersections
from .test_region import TestRegion, TestAreaUtilities
from .test_point import TestPoint
from .test_rectangle import TestRectangle
from .test_segment import TestSegment
from .test_segment_manager import TestSegmentManager
from .test_polygon_manager import TestPolygonManager
from .test_vector_manager import TestVectorManager
from .test_circle_manager import TestCircleManager
from .test_ellipse_manager import TestEllipseManager, TestEllipseReuseMatching, TestEllipseScaleAtRightAngles
from .test_ellipse_naming import TestEllipseNameModel, TestEllipseNamingOnCanvas
from .test_name_uniqueness import TestCircleNameModel, TestNamesOnCanvas, TestUniqueSuffix
from .test_colored_area_manager import TestColoredAreaManager
from .test_function_manager import TestFunctionManager
from .test_function_features import TestFunctionFeaturesAlgorithm, TestFunctionFeaturesCanvas
from .test_object_intersections import TestObjectIntersectionsCanvas
from .test_function_analysis import (
    TestFunctionAreaTranslation,
    TestFunctionRedefinition,
    TestFunctionTangentGuard,
    TestFunctionTranslationAnalysis,
    TestLimitsCannotHang,
    TestOddRootPowerNote,
    TestRemovableDiscontinuities,
)
from .test_parametric_function import (
    TestParametricFunction,
    TestParametricFunctionRenderable,
    TestParametricFunctionDiscontinuities,
    TestExpressionValidatorParametric,
)
from .test_parametric_function_manager import TestParametricFunctionManager
from .test_polar_function_manager import TestPolarFunctionTools
from .test_implicit_curves import (
    TestImplicitCurveTools,
    TestImplicitParameters,
    TestImplicitPlotterInBrython,
    TestImplicitRendering,
)
from .test_arc_length import TestArcLengthTool
from .test_canvas_name_tools import TestCanvasNameTools
from .test_parameters import (
    TestAnimation,
    TestCopiesAndRestore,
    TestNamespaceOwner,
    TestObjectsFollowParameters,
    TestSetParameter,
    TestSliderPanel,
)
from .test_data_tab import TestDataIntake, TestDataPanel, TestFilesOfBothKinds
from .test_datasets import TestDatasetColumnsInTools, TestDatasets
from .test_custom_regression import TestCustomRegression
from .test_tangent_manager import (
    TestTangentToFunction,
    TestNormalToFunction,
    TestTangentToCircle,
    TestTangentToEllipse,
    TestTangentToParametricFunction,
    TestTangentAtCornersAndJumps,
    TestTangentFunctions,
    TestUndoRedo as TestTangentUndoRedo,
)
from .test_construction_manager import (
    TestConstructMidpoint,
    TestConstructPerpendicularBisector,
    TestConstructPerpendicularFromPoint,
    TestConstructAngleBisector,
    TestConstructParallelLine,
    TestConstructCircumcircle,
    TestConstructIncircle,
    TestConstructionFunctions,
)
from .test_relation_inspector import (
    TestParallel,
    TestPerpendicular,
    TestCollinear,
    TestConcyclic,
    TestEqualLength,
    TestSimilarTriangles,
    TestCongruentTriangles,
    TestTangent,
    TestConcurrent,
    TestPointOnLine,
    TestPointOnCircle,
    TestAutoInspect,
    TestInspectErrors,
)
from .test_polygon_canonicalizer import TestPolygonCanonicalizer
from .test_geometry_functions import (
    TestEllipseFormula,
    TestIsRectangleScale,
    TestPointOnSegmentTolerance,
    TestCircumcenterPrecision,
    TestNumericalDerivativeScale,
)
from .test_triangle import TestTriangle
from .test_quadrilateral import TestQuadrilateral
from .test_pentagon import TestPentagon
from .test_hexagon import TestHexagon
from .test_heptagon import TestHeptagon
from .test_octagon import TestOctagon
from .test_nonagon import TestNonagon
from .test_decagon import TestDecagon
from .test_generic_polygon import TestGenericPolygon
from .test_vector import TestVector
from .test_angle import TestAngle
from .test_angle_manager import TestAngleManager
from .test_undo_redo_manager import TestUndoRedoManager
from .test_arc_manager import TestArcManager
from .test_workspace_manager import (
    TestWorkspaceLabelRestore,
    TestWorkspaceManagerHelperMethods,
    TestWorkspaceManagerOrchestration,
    TestWorkspaceSegmentPersistence,
)
from .test_workspace_plots import TestWorkspacePlotsRestore
from .test_workspace_round_trip import TestWorkspaceRoundTrip
from .test_logarithms import TestEveryEvaluatorAgrees, TestOlderDrawings, TestResultNote
from .test_saved_workspace_fixtures import TestSavedWorkspaceFixtures
from .test_auto_triangles import TestAutoTriangles
from .test_loci import TestLoci
from .test_general_relation import TestGeneralRelation
from .test_points_on_curves import TestPointsOnCurves
from .test_curve_constructions_following import (
    TestIntersectionsBesidePointsThatStay,
    TestIntersectionsFollow,
    TestIntersectionsMarkedAgain,
    TestTangentsFollow,
)
from .test_construction_following import (
    TestArcsOnFollowingCircles,
    TestCanvasTextOfConstructions,
    TestConstructingAgain,
    TestConstructionsFollow,
    TestDeletedPartsOfConstructions,
    TestMovedConstructedObjects,
    TestRunsOfMoves,
    TestUndefinedConstructions,
)
from .test_coincident_points import (
    TestCollapsedFigures,
    TestRoundedCoordinates,
    TestToolsOnCoincidentPoints,
    TestToolsStillRefuseFlatInput,
)
from .test_zoom import (
    TestZoomXAxisRange,
    TestZoomYAxisRange,
    TestZoomAspectRatios,
    TestZoomEdgeCases,
)
from .test_function_bounded_colored_area_integration import TestFunctionBoundedColoredAreaIntegration
from .test_optimized_renderers import TestOptimizedRendererParity
from .test_renderer_logic import TestRendererLogic
from .test_renderer_selection import TestRendererSelection
from .test_canvas2d_batching import TestCanvas2DBatching, TestRenderPlanReprojection
from .test_canvas_snapshot import TestCanvasSnapshotter, TestCanvasSnapshotterSvgDecode, TestSnapshotSize
from .test_drawable_renderers import (
    TestVectorRenderer,
    TestAngleRenderer,
    TestEllipseRenderer,
    TestLabelRenderer,
    TestPointLabelRenderer,
    TestSegmentLabelRenderer,
    TestCircleArcRenderer,
    TestRendererEdgeCases as TestDrawableRendererEdgeCases,
)
from .test_base_drawable_manager import TestBaseDrawableManager
from .test_point_manager import TestPointManagerUpdates
from .test_bar_renderer import TestBarRenderer
from .test_data_plots import TestDataPlotRendering, TestDataPlotTools
from .test_sequence_plots import TestSequenceArithmetic, TestSequencePlotRendering, TestSequencePlotTools
from .test_function_renderables import (
    TestFunctionRenderable,
    TestFunctionsBoundedAreaRenderable,
    TestSegmentsBoundedAreaRenderable,
    TestBoundaryExtension,
    TestRenderableEdgeCases,
)
from .test_piecewise_function import (
    TestPiecewiseFunctionInterval,
    TestPiecewiseFunction,
    TestPiecewiseFunctionRendering,
    TestPiecewiseFunctionUndefinedAt,
    TestPiecewiseFunctionEdgeCases,
)
from .test_renderer_edge_cases import (
    TestPointEdgeCases,
    TestSegmentEdgeCases,
    TestCircleEdgeCases,
    TestVectorEdgeCases,
    TestEllipseEdgeCases,
    TestLabelEdgeCases,
    TestCartesianEdgeCases,
)
from .test_font_helpers import TestCoerceFontSize, TestComputeZoomAdjustedFontSize
from .test_colored_area_helpers import (
    TestPointsClose,
    TestPathsFormSingleLoop,
    TestFilterValidPoints,
    TestRenderColoredAreaHelper,
)
from .test_transformations_manager import TestTransformationsManager
from .test_transforms import TestTransforms
from .test_area_expression_evaluator import (
    TestAreaCalculation,
    TestRegionGeneration,
)
from .test_polar_grid import TestPolarGrid, TestPolarGridConversions
from .test_coordinate_system_manager import (
    TestCoordinateSystemManager,
    TestCoordinateSystemManagerCanvasIntegration,
)
from .test_slash_commands import (
    TestSlashCommandHandler,
    TestEssentialCommands,
    TestCanvasViewCommands,
    TestUtilityCommands,
    TestCommandResult,
    TestEditDistance,
    TestModelCommand,
    TestVisionCommand,
    TestCommandAutocomplete,
    TestWorkspaceSuggestions,
    TestModelSuggestions,
    TestExpandableContent,
    TestExportCommandOutput,
    TestStatusCommandOutput,
)
from .test_math_symbols import (
    TestMathSymbolTable,
    TestAltShortcutLookup,
    TestLatexWordTail,
    TestLatexCompletion,
    TestRecentSymbols,
    TestPaletteGridNavigation,
)
from .test_math_symbol_input import (
    TestMathSymbolInsertion,
    TestMathSymbolInputKeys,
    TestMathSymbolPopups,
    TestEverySymbol,
    TestCommandAutocompleteModifiers,
)
from .test_image_attachment import (
    TestAttachedImagesState,
    TestImageValidation,
    TestPayloadGeneration,
    TestSlashCommandImage,
    TestImageLimitLogic,
    TestImageRemovalLogic,
    TestPreviewAreaLogic,
    TestModalLogic,
    TestMessageElementWithImages,
    TestDataURLParsing,
    TestImageOnlySending,
)
from .test_tool_call_log import TestToolCallLog
from .test_canvas_backup import TestCanvasBackup
from .test_chat_persistence import (
    TestChatTranscript,
    TestChatUIRecordAndRestore,
    TestChatPersistenceManager,
    TestWorkspaceManagerChat,
)
from .test_chat_html_safety import (
    TestAutocompleteHtmlSafety,
    TestChatHtmlSafety,
    TestMathJaxHrefDisabled,
    TestMathOutputSanitizer,
)
from .test_chat_math_typeset import TestChatMathTypeset
from .test_chat_math_typeset_queue import TestChatMathTypesetQueue, TestChatScrollAfterTypeset
from .test_turn_metrics import (
    TestTurnAggregation,
    TestFooterFormatting,
    TestTurnMetricsCollector,
    TestMetricsFooterElement,
    TestTurnOutcomes,
    TestTurnBookkeeping,
    TestTurnLifecycle,
)
from .test_prompt_canvas_state import TestCurveExtents, TestNewCurves, TestPromptCanvasSize, TestPromptCarriesViewInfo
from .test_numeric_solver import (
    TestNumericSolverHelpers,
    TestNumericSolverIntegration,
    TestNumericSolverFallback,
    TestJacobianComputation,
    TestExpressionEvaluation,
)
from .test_error_recovery import TestErrorRecovery
from .test_ai_response_endings import TestAIResponseEndings
from .test_turn_model_pinning import TestSearchToolsModel, TestTurnModelPinning
from .test_vision_send_cancellation import TestVisionSendCancellation
from .test_tts_controller import (
    TestTTSControllerState,
    TestTTSControllerSettings,
    TestTTSControllerSingleton,
    TestTTSControllerSpeak,
    TestTTSControllerErrorHandling,
)
from .brython_io import BrythonTestStream
from .ai_result_formatter import AITestResult

from .test_action_trace_collector import (
    TestComputeStateDelta,
    TestComputeStateDeltaCanvasShape,
    TestBuildTrace,
    TestStoreAndRetrieve,
    TestExportTracesJson,
    TestCompactSummary,
)
from .test_scenario_hooks import (
    TestScenarioHookHelpers,
    TestScenarioHookCanvas,
    TestScenarioHookEndpoints,
    TestScenarioHookFitView,
    TestToolBatchTraceFailure,
    TestTurnUndoGroup,
)
from .test_result_processor_traced import TestGetResultsTraced
from .test_tool_batch_results import (
    TestEditRefusalGuidance,
    TestStatisticsToolResults,
    TestToolBatchUndo,
    TestToolErrorResults,
    TestToolNoOpResults,
)
from .test_tool_result_serialization import (
    TestGraphAnalysisResultsAreJson,
    TestIsJsonPlain,
    TestJsonSafe,
    TestPassthroughCheck,
    TestSendPathFallback,
)
from .test_explanation_chat import TestExplanationAndTheAssistant, TestExplanationInTheChat
from .test_explanation_controls import (
    TestExplanationBar,
    TestExplanationKeys,
    TestExplanationMarks,
    TestExplanationPointer,
)
from .test_explanation_mode import (
    TestExplanationAndSliders,
    TestExplanationLeavesTheCanvasAlone,
    TestExplanationMode,
)
from .test_starting_view import TestLabelSizeAcrossTheStartingView, TestSavedView, TestStartingView
from .test_view_undo_and_no_ops import TestNoOpUpdates, TestPolarGridReset, TestViewUndo
from .test_tool_null_and_no_op_results import (
    TestCircleArcUpdate,
    TestNamelessGraph,
    TestNullArguments,
    TestTruthfulNoOps,
)
from .test_names_and_persistence import (
    TestRequestedNamesAreReported,
    TestColoredAreaNullStyle,
    TestSegmentAreaHasNoSideEffects,
    TestRegressionReportsReusedPoints,
    TestWorkspaceRoundTripKeepsStyles,
)
from .test_base_telemetry import (
    TestBaseTelemetryInit,
    TestBaseTelemetryReset,
    TestBaseTelemetryBeginFrame,
    TestBaseTelemetryTiming,
    TestBaseTelemetryRecordPlanBuild,
    TestBaseTelemetryRecordPlanApply,
    TestBaseTelemetryRecordPlanMiss,
    TestBaseTelemetryRecordPlanSkip,
    TestBaseTelemetryCartesian,
    TestBaseTelemetryAdapterEvent,
    TestBaseTelemetryBatchDepth,
    TestBaseTelemetrySnapshot,
    TestBaseTelemetryDrain,
    TestBaseTelemetryNewDrawableBucket,
    TestCanvas2DTelemetryOverride,
    TestSvgTelemetry,
)


class Tests:
    """Encapsulates execution and formatting of client-side tests."""

    @classmethod
    def run_tests(cls) -> Dict[str, Any]:
        print("[ClientTests] run_tests invoked.")
        test_runner = cls()
        try:
            suite = test_runner._create_test_suite()
            print("[ClientTests] Test suite created.")
            result = test_runner._run_test_suite(suite)
            print("[ClientTests] Test suite execution finished.")
            return test_runner._format_results_for_ai(result)
        except Exception as exc:  # pragma: no cover - defensive path
            print(f"[ClientTests] Exception during run_tests: {repr(exc)}")
            traceback.print_exc()
            return test_runner._create_error_result(str(exc))

    @classmethod
    async def run_tests_async(
        cls,
        progress_callback: Callable[[int, int], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> Dict[str, Any]:
        """Run tests asynchronously, yielding to browser between test classes.

        Args:
            progress_callback: Optional callback(completed, total) for progress updates.
            should_stop: Optional callback that returns True if tests should be stopped.

        Returns:
            Test results in the same format as run_tests(), with 'stopped' key if cancelled.
        """
        print("[ClientTests] run_tests_async invoked.")
        test_runner = cls()
        stopped = False
        try:
            test_cases = test_runner._get_test_cases()
            total = len(test_cases)
            print(f"[ClientTests] Running {total} test classes asynchronously.")
            await cls.prepare_async()

            loader = unittest.TestLoader()
            custom_stream = BrythonTestStream()
            combined_result = AITestResult(cast(Any, custom_stream), descriptions=True, verbosity=2)

            print("\n========================= TEST OUTPUT =========================")
            for i, test_case in enumerate(test_cases):
                # Check if stop was requested
                if should_stop and should_stop():
                    print(f"[ClientTests] Stop requested after {i} test classes.")
                    stopped = True
                    break

                # Yield to browser to keep UI responsive
                await aio.sleep(0)

                suite = unittest.TestSuite()
                suite.addTest(loader.loadTestsFromTestCase(test_case))
                suite.run(combined_result)

                if progress_callback:
                    progress_callback(i + 1, total)

            print("===============================================================\n")
            if stopped:
                print("[ClientTests] Async test execution stopped by user.")
            else:
                print("[ClientTests] Async test execution finished.")

            results = test_runner._format_results_for_ai(combined_result)
            results["stopped"] = stopped
            return results
        except Exception as exc:  # pragma: no cover - defensive path
            print(f"[ClientTests] Exception during run_tests_async: {repr(exc)}")
            traceback.print_exc()
            return test_runner._create_error_result(str(exc))

    @classmethod
    async def prepare_async(cls) -> None:
        """Await each test class's ``prepare_async`` classmethod, before any test runs.

        Tests run synchronously, so no promise settles while they run. A test class
        that has to wait for one (a typeset loading a TeX extension, say) does that
        work in an async ``prepare_async`` classmethod and its tests check the outcome.
        """
        for test_case in cls()._get_test_cases():
            prepare = getattr(test_case, "prepare_async", None)
            if prepare is None:
                continue
            try:
                await prepare()
            except Exception as exc:
                print(f"[ClientTests] {test_case.__name__}.prepare_async failed: {repr(exc)}")
                traceback.print_exc()

    def _get_test_cases(self) -> List[Type[unittest.TestCase]]:
        """Return the list of test case classes to run."""
        return [
            TestOptimizedRendererParity,
            # TestRendererPerformance,
            TestRendererLogic,
            TestRendererSelection,
            TestCanvas2DBatching,
            TestRenderPlanReprojection,
            TestSnapshotSize,
            TestCanvasSnapshotter,
            TestCanvasSnapshotterSvgDecode,
            TestChatMessageMenu,
            TestScreenOffsetLabelLayout,
            TestBarManager,
            TestBarRenderer,
            TestDataPlotRendering,
            TestDataPlotTools,
            TestSequencePlotRendering,
            TestSequenceArithmetic,
            TestSequencePlotTools,
            TestVectorRenderer,
            TestAngleRenderer,
            TestEllipseRenderer,
            TestLabelRenderer,
            TestPointLabelRenderer,
            TestSegmentLabelRenderer,
            TestCircleArcRenderer,
            TestDrawableRendererEdgeCases,
            TestBaseDrawableManager,
            TestPointManagerUpdates,
            TestFunctionRenderable,
            TestFunctionsBoundedAreaRenderable,
            TestSegmentsBoundedAreaRenderable,
            TestBoundaryExtension,
            TestRenderableEdgeCases,
            TestPiecewiseFunctionInterval,
            TestPiecewiseFunction,
            TestPiecewiseFunctionRendering,
            TestPiecewiseFunctionUndefinedAt,
            TestPiecewiseFunctionEdgeCases,
            TestPointEdgeCases,
            TestSegmentEdgeCases,
            TestCircleEdgeCases,
            TestVectorEdgeCases,
            TestEllipseEdgeCases,
            TestLabelEdgeCases,
            TestCartesianEdgeCases,
            TestWorkspaceSegmentPersistence,
            TestWorkspaceLabelRestore,
            TestWorkspaceManagerHelperMethods,
            TestWorkspaceManagerOrchestration,
            TestWorkspacePlotsRestore,
            TestWorkspaceRoundTrip,
            TestEveryEvaluatorAgrees,
            TestOlderDrawings,
            TestResultNote,
            TestSavedWorkspaceFixtures,
            TestAutoTriangles,
            TestConstructionsFollow,
            TestConstructingAgain,
            TestMovedConstructedObjects,
            TestRunsOfMoves,
            TestDeletedPartsOfConstructions,
            TestUndefinedConstructions,
            TestIntersectionsFollow,
            TestIntersectionsBesidePointsThatStay,
            TestIntersectionsMarkedAgain,
            TestTangentsFollow,
            TestPointsOnCurves,
            TestLoci,
            TestGeneralRelation,
            TestArcsOnFollowingCircles,
            TestCanvasTextOfConstructions,
            TestToolsOnCoincidentPoints,
            TestRoundedCoordinates,
            TestCollapsedFigures,
            TestToolsStillRefuseFlatInput,
            TestDeleteCascades,
            TestStaleGeometry,
            TestMathFunctions,
            TestNumberTheory,
            TestEquationSolving,
            TestInequalityHelpers,
            TestInequalitySolverSympy,
            TestInequalitySolverWithoutSympy,
            TestStepCheckerHelpers,
            TestStepCheckerSympy,
            TestStepCheckerWithoutSympy,
            TestRelationSteps,
            TestTaylorSympy,
            TestTaylorWithoutSympy,
            TestPartialFractionsSympy,
            TestPartialFractionsWithoutSympy,
            TestClosedFormSumsSympy,
            TestClosedFormSumsWithoutSympy,
            TestCasKnownAnswers,
            TestCasWithoutSympy,
            TestCasSympyAnswers,
            TestSequencesAndSeries,
            TestSequencesAndSeriesEvaluate,
            TestPeriodicityDetection,
            TestPeriodicityEdgeCases,
            TestGeometryUtils,
            TestConvexHull,
            TestPointInConvexHull,
            TestGraphLayout,
            TestGraphLayoutVisibility,
            TestGraphManager,
            TestGraphTools,
            TestGraphUtils,
            TestStatisticsDistributions,
            TestDistributionNumericsInBrython,
            TestInferenceToolsInBrython,
            TestStatisticsManager,
            TestDistributionsBeyondNormal,
            TestRegressionCanvas,
            TestPointNameCollisions,
            TestAnalyzeGraphShortestPath,
            TestAnalyzeGraphMST,
            TestAnalyzeGraphTopologicalSort,
            TestAnalyzeGraphBridges,
            TestAnalyzeGraphArticulationPoints,
            TestAnalyzeGraphEulerStatus,
            TestAnalyzeGraphBipartite,
            TestAnalyzeGraphBFSDFS,
            TestAnalyzeGraphTreeOperations,
            TestAnalyzeGraphTreeTransforms,
            TestAnalyzeGraphEdgeCases,
            TestAnalyzeGraphCompleteGraph,
            TestAnalyzeGraphGridGraph,
            TestAnalyzeGraphConvexHull,
            TestAnalyzeGraphPointInHull,
            TestPathElements,
            TestIntersections,
            TestRegion,
            TestAreaUtilities,
            TestPolygonCanonicalizer,
            TestEllipseFormula,
            TestIsRectangleScale,
            TestPointOnSegmentTolerance,
            TestCircumcenterPrecision,
            TestNumericalDerivativeScale,
            TestDrawableNameGenerator,
            TestPoint,
            TestSegment,
            TestSegmentManager,
            TestPolygonManager,
            TestVectorManager,
            TestCircleManager,
            TestEllipseManager,
            TestEllipseReuseMatching,
            TestEllipseScaleAtRightAngles,
            TestEllipseNameModel,
            TestEllipseNamingOnCanvas,
            TestUniqueSuffix,
            TestCircleNameModel,
            TestNamesOnCanvas,
            TestColoredAreaManager,
            TestTransformationsManager,
            TestTransforms,
            TestFunctionManager,
            TestFunctionFeaturesAlgorithm,
            TestFunctionFeaturesCanvas,
            TestObjectIntersectionsCanvas,
            TestFunctionTranslationAnalysis,
            TestFunctionRedefinition,
            TestFunctionTangentGuard,
            TestFunctionAreaTranslation,
            TestRemovableDiscontinuities,
            TestLimitsCannotHang,
            TestOddRootPowerNote,
            TestParametricFunction,
            TestParametricFunctionRenderable,
            TestParametricFunctionDiscontinuities,
            TestExpressionValidatorParametric,
            TestParametricFunctionManager,
            TestPolarFunctionTools,
            TestImplicitCurveTools,
            TestImplicitRendering,
            TestImplicitPlotterInBrython,
            TestImplicitParameters,
            TestArcLengthTool,
            TestCanvasNameTools,
            TestSetParameter,
            TestObjectsFollowParameters,
            TestCopiesAndRestore,
            TestNamespaceOwner,
            TestAnimation,
            TestSliderPanel,
            TestDatasetColumnsInTools,
            TestDatasets,
            TestDataPanel,
            TestDataIntake,
            TestFilesOfBothKinds,
            TestCustomRegression,
            TestTangentToFunction,
            TestNormalToFunction,
            TestTangentToCircle,
            TestTangentToEllipse,
            TestTangentToParametricFunction,
            TestTangentAtCornersAndJumps,
            TestTangentFunctions,
            TestTangentUndoRedo,
            TestConstructMidpoint,
            TestConstructPerpendicularBisector,
            TestConstructPerpendicularFromPoint,
            TestConstructAngleBisector,
            TestConstructParallelLine,
            TestConstructCircumcircle,
            TestConstructIncircle,
            TestConstructionFunctions,
            TestParallel,
            TestPerpendicular,
            TestCollinear,
            TestConcyclic,
            TestEqualLength,
            TestSimilarTriangles,
            TestCongruentTriangles,
            TestTangent,
            TestConcurrent,
            TestPointOnLine,
            TestPointOnCircle,
            TestAutoInspect,
            TestInspectErrors,
            TestVector,
            TestTriangle,
            TestQuadrilateral,
            TestPentagon,
            TestHexagon,
            TestHeptagon,
            TestOctagon,
            TestNonagon,
            TestDecagon,
            TestGenericPolygon,
            TestRectangle,
            TestCircle,
            TestCircleArc,
            TestAngle,
            TestAngleManager,
            TestUndoRedoManager,
            TestArcManager,
            TestEllipse,
            TestFunction,
            TestFunctionUndefinedAt,
            TestFunctionsBoundedColoredArea,
            TestFunctionSegmentBoundedColoredArea,
            TestClosedShapeColoredArea,
            TestSegmentsBoundedColoredArea,
            TestCartesian2Axis,
            TestCanvas,
            TestCanvasHelperMethods,
            TestZoomXAxisRange,
            TestZoomYAxisRange,
            TestZoomAspectRatios,
            TestZoomEdgeCases,
            TestExpressionValidator,
            TestExpressionFunctions,
            TestCompiledExpression,
            TestExpressionEvaluatorZeroResults,
            TestProcessFunctionCalls,
            TestProcessFunctionCallsPlotTools,
            TestLabel,
            TestCustomDrawableNames,
            TestThrottle,
            TestWindowMocks,
            TestCanvasEventHandlerTouch,
            TestDrawableDependencyManager,
            TestDrawableManagerRegionLookup,
            TestDrawablesContainer,
            TestFunctionBoundedColoredAreaIntegration,
            TestLinearAlgebraUtils,
            TestEigs,
            TestLup,
            TestQr,
            TestRrefExpression,
            TestCoerceFontSize,
            TestComputeZoomAdjustedFontSize,
            TestPointsClose,
            TestPathsFormSingleLoop,
            TestFilterValidPoints,
            TestRenderColoredAreaHelper,
            TestAreaCalculation,
            TestRegionGeneration,
            TestPolarGrid,
            TestPolarGridConversions,
            TestCoordinateSystemManager,
            TestCoordinateSystemManagerCanvasIntegration,
            TestSlashCommandHandler,
            TestEssentialCommands,
            TestCanvasViewCommands,
            TestUtilityCommands,
            TestCommandResult,
            TestEditDistance,
            TestModelCommand,
            TestVisionCommand,
            TestCommandAutocomplete,
            TestWorkspaceSuggestions,
            TestModelSuggestions,
            TestExpandableContent,
            TestExportCommandOutput,
            TestStatusCommandOutput,
            TestMathSymbolTable,
            TestAltShortcutLookup,
            TestLatexWordTail,
            TestLatexCompletion,
            TestRecentSymbols,
            TestPaletteGridNavigation,
            TestMathSymbolInsertion,
            TestMathSymbolInputKeys,
            TestMathSymbolPopups,
            TestEverySymbol,
            TestCommandAutocompleteModifiers,
            TestAttachedImagesState,
            TestImageValidation,
            TestPayloadGeneration,
            TestSlashCommandImage,
            TestImageLimitLogic,
            TestImageRemovalLogic,
            TestPreviewAreaLogic,
            TestModalLogic,
            TestMessageElementWithImages,
            TestDataURLParsing,
            TestImageOnlySending,
            TestToolCallLog,
            TestChatTranscript,
            TestChatUIRecordAndRestore,
            TestChatPersistenceManager,
            TestWorkspaceManagerChat,
            TestCanvasBackup,
            TestChatHtmlSafety,
            TestAutocompleteHtmlSafety,
            TestMathJaxHrefDisabled,
            TestMathOutputSanitizer,
            TestChatMathTypeset,
            TestChatMathTypesetQueue,
            TestChatScrollAfterTypeset,
            TestTurnAggregation,
            TestFooterFormatting,
            TestTurnMetricsCollector,
            TestMetricsFooterElement,
            TestTurnOutcomes,
            TestTurnBookkeeping,
            TestTurnLifecycle,
            TestPromptCanvasSize,
            TestNewCurves,
            TestCurveExtents,
            TestPromptCarriesViewInfo,
            TestMathjsGuard,
            TestNumberFormatting,
            TestNumericSolverHelpers,
            TestNumericSolverIntegration,
            TestNumericSolverFallback,
            TestJacobianComputation,
            TestExpressionEvaluation,
            TestErrorRecovery,
            TestVisionSendCancellation,
            TestAIResponseEndings,
            TestTurnModelPinning,
            TestSearchToolsModel,
            TestTTSControllerState,
            TestTTSControllerSettings,
            TestTTSControllerSingleton,
            TestTTSControllerSpeak,
            TestTTSControllerErrorHandling,
            TestComputeStateDelta,
            TestComputeStateDeltaCanvasShape,
            TestScenarioHookHelpers,
            TestScenarioHookCanvas,
            TestScenarioHookEndpoints,
            TestScenarioHookFitView,
            TestToolBatchTraceFailure,
            TestTurnUndoGroup,
            TestBuildTrace,
            TestStoreAndRetrieve,
            TestExportTracesJson,
            TestCompactSummary,
            TestGetResultsTraced,
            TestToolBatchUndo,
            TestToolNoOpResults,
            TestToolErrorResults,
            TestStatisticsToolResults,
            TestEditRefusalGuidance,
            TestJsonSafe,
            TestGraphAnalysisResultsAreJson,
            TestSendPathFallback,
            TestPassthroughCheck,
            TestIsJsonPlain,
            TestViewUndo,
            TestExplanationLeavesTheCanvasAlone,
            TestExplanationMode,
            TestExplanationAndSliders,
            TestExplanationBar,
            TestExplanationKeys,
            TestExplanationPointer,
            TestExplanationMarks,
            TestExplanationInTheChat,
            TestExplanationAndTheAssistant,
            TestStartingView,
            TestLabelSizeAcrossTheStartingView,
            TestSavedView,
            TestPolarGridReset,
            TestNoOpUpdates,
            TestCircleArcUpdate,
            TestNamelessGraph,
            TestNullArguments,
            TestTruthfulNoOps,
            TestRequestedNamesAreReported,
            TestColoredAreaNullStyle,
            TestSegmentAreaHasNoSideEffects,
            TestRegressionReportsReusedPoints,
            TestWorkspaceRoundTripKeepsStyles,
            TestBaseTelemetryInit,
            TestBaseTelemetryReset,
            TestBaseTelemetryBeginFrame,
            TestBaseTelemetryTiming,
            TestBaseTelemetryRecordPlanBuild,
            TestBaseTelemetryRecordPlanApply,
            TestBaseTelemetryRecordPlanMiss,
            TestBaseTelemetryRecordPlanSkip,
            TestBaseTelemetryCartesian,
            TestBaseTelemetryAdapterEvent,
            TestBaseTelemetryBatchDepth,
            TestBaseTelemetrySnapshot,
            TestBaseTelemetryDrain,
            TestBaseTelemetryNewDrawableBucket,
            TestCanvas2DTelemetryOverride,
            TestSvgTelemetry,
        ]

    def _create_test_suite(self) -> unittest.TestSuite:
        suite = unittest.TestSuite()
        loader = unittest.TestLoader()
        test_cases = self._get_test_cases()

        for test_case in test_cases:
            print(f"[ClientTests] Loading tests for {test_case.__name__}.")
            suite.addTest(loader.loadTestsFromTestCase(test_case))

        return suite

    def _run_test_suite(self, suite: unittest.TestSuite) -> AITestResult:
        print("\n========================= TEST OUTPUT =========================")
        custom_stream = BrythonTestStream()
        runner = unittest.TextTestRunner(
            stream=cast(Any, custom_stream),
            resultclass=AITestResult,
            verbosity=2,
        )
        print("[ClientTests] Beginning unittest runner.")
        result = cast(AITestResult, runner.run(suite))
        print("[ClientTests] Unittest runner completed.")
        print("===============================================================\n")
        return result

    def _format_results_for_ai(self, result: AITestResult) -> Dict[str, Any]:
        failures_details = self._format_failures(result.failures)
        errors_details = self._format_errors(result.errors)
        return {
            "failures": failures_details,
            "errors": errors_details,
            "summary": {
                "tests": result.testsRun,
                "failures": len(result.failures),
                "errors": len(result.errors),
            },
            "output": None,
        }

    def _format_failures(
        self,
        failures: List[Tuple[unittest.TestCase, str]],
    ) -> List[Dict[str, str]]:
        details: List[Dict[str, str]] = []
        for test, error_msg in failures:
            error_message = self._extract_assertion_message(error_msg)
            details.append({"test": str(test), "error": error_message})
        return details

    def _format_errors(
        self,
        errors: List[Tuple[unittest.TestCase, str]],
    ) -> List[Dict[str, str]]:
        details: List[Dict[str, str]] = []
        for test, error_msg in errors:
            error_message = self._extract_error_message(error_msg)
            details.append({"test": str(test), "error": error_message})
        return details

    def _extract_assertion_message(self, error_msg: str) -> str:
        if "AssertionError:" in error_msg:
            return "AssertionError: " + error_msg.split("AssertionError:", 1)[1].strip()
        return self._extract_error_message(error_msg)

    def _extract_error_message(self, error_msg: str) -> str:
        lines = [line for line in error_msg.split("\n") if line.strip()]
        return lines[-1] if lines else error_msg

    def _create_error_result(self, error_message: str) -> Dict[str, Any]:
        formatted_message = f"Error running tests: {error_message}"
        print(f"\nERROR: {formatted_message}")
        return {
            "failures": [],
            "errors": [
                {
                    "test": "unittest.run",
                    "error": formatted_message,
                }
            ],
            "summary": {
                "tests": 0,
                "failures": 0,
                "errors": 1,
            },
        }


def run_tests() -> Dict[str, Any]:
    return Tests.run_tests()


async def run_tests_async(
    progress_callback: Callable[[int, int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Dict[str, Any]:
    """Run tests asynchronously, yielding to browser between test classes."""
    return await Tests.run_tests_async(progress_callback, should_stop)
