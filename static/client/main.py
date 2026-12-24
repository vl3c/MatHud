"""
MatHud Client-Side Application Entry Point

Initializes the browser-based Python environment for mathematical canvas operations.
Sets up the SVG canvas, AI communication interface, and event handling system.

Components Initialized:
    - Canvas: SVG-based mathematical visualization system
    - AIInterface: Communication bridge to backend AI services
    - CanvasEventHandler: User interaction and input processing

Dependencies:
    - Brython: Python-in-browser runtime environment
    - browser.document: DOM access for SVG manipulation
    - Custom modules: canvas, ai_interface, canvas_event_handler
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple

from chat.ai_interface import AIInterface
from chat.data_intake import DataIntake, writes_decimal_comma
from browser import aio, document, window
from explanation.explanation_mode import ExplanationMode
from view.canvas import Canvas
from view.chat_tabs import ChatTabs
from view.data_panel import DataPanel
from view.parameter_animation import ParameterAnimator
from view.parameter_panel import ParameterPanel
from workspace.canvas_backup_manager import CanvasBackupManager
from view.canvas_event_handler import CanvasEventHandler
from chat.math_symbol_input import MathSymbolInput
from testing.scenario_hooks import ScenarioHooks

# Module-level reference for programmatic test access
_ai_interface: Optional[AIInterface] = None
_math_symbol_input: Optional[MathSymbolInput] = None
_test_results: Optional[str] = None
_tests_running: bool = False


def start_tests() -> str:
    """Start running tests asynchronously with UI feedback.

    Call this to begin test execution. Poll getMatHudTestResults() to check completion.
    Also updates the UI like clicking the Run Tests button would.
    Exposed on window as: window.startMatHudTests()

    Returns:
        JSON string with status: "started", "already_running", or "error"
    """
    global _test_results, _tests_running

    if _tests_running:
        return str(window.JSON.stringify({"status": "already_running"}))

    if _ai_interface is None:
        return str(window.JSON.stringify({"status": "error", "error": "AIInterface not initialized"}))

    _tests_running = True
    _test_results = None

    # Disable button and show user message (like the button does)
    try:
        if "run-tests-button" in document:
            document["run-tests-button"].disabled = True
        _ai_interface._print_user_message_in_chat("Run tests (programmatic)")
    except Exception:
        pass  # UI update is optional

    async def execute_tests() -> None:
        global _test_results, _tests_running
        ai_interface = _ai_interface
        try:
            if ai_interface is None:
                raise RuntimeError("AIInterface not initialized")

            # Yields to the browser between test classes: run in one block, the suite
            # cannot be polled and the tab's memory grows past 10 GB.
            results = await ai_interface.run_tests_async()
            _test_results = window.JSON.stringify(results)

            # Format and display results in chat (like the button does)
            summary = (
                f"### Test Results\n\n"
                f"- **Tests Run:** {results.get('tests_run', 0)}\n"
                f"- **Failures:** {results.get('failures', 0)}\n"
                f"- **Errors:** {results.get('errors', 0)}\n"
            )

            if results.get("failing_tests"):
                summary += "\n#### Failures:\n"
                for fail in results["failing_tests"]:
                    summary += f"- **{fail['test']}**: {fail['error']}\n"

            if results.get("error_tests"):
                summary += "\n#### Errors:\n"
                for err in results["error_tests"]:
                    summary += f"- **{err['test']}**: {err['error']}\n"

            ai_interface._print_ai_message_in_chat(summary)

        except Exception as e:
            _test_results = window.JSON.stringify(
                {
                    "tests_run": 0,
                    "failures": 0,
                    "errors": 1,
                    "failing_tests": [],
                    "error_tests": [{"test": "Test Runner", "error": str(e)}],
                }
            )
            if ai_interface is not None:
                ai_interface._print_ai_message_in_chat(f"Error running tests: {str(e)}")
        finally:
            _tests_running = False
            # Re-enable button
            try:
                if "run-tests-button" in document:
                    document["run-tests-button"].disabled = False
            except Exception:
                pass

    # Schedule test execution to run asynchronously
    window.setTimeout(lambda: aio.run(execute_tests()), 10)
    return str(window.JSON.stringify({"status": "started"}))


def get_test_results() -> str:
    """Get test results if available.

    Exposed on window as: window.getMatHudTestResults()

    Returns:
        JSON string with test results, or status if not ready:
        - {"status": "running"} if tests are still running
        - {"status": "no_results"} if no tests have been run
        - Full test results JSON if complete
    """
    if _tests_running:
        return str(window.JSON.stringify({"status": "running"}))

    if _test_results is None:
        return str(window.JSON.stringify({"status": "no_results"}))

    return _test_results


def start_perf_benchmark(options_json: str = "{}") -> str:
    """Start the rendering and expression benchmark (see perf_benchmark.py); JSON in, JSON out.

    Exposed on window as: window.startMatHudPerfBenchmark(optionsJson); poll
    window.getMatHudPerfBenchmarkResult(). Imported on first use so normal page loads
    don't load the benchmark or its test scenes.
    """
    from testing.perf_benchmark import start_benchmark_json

    return str(start_benchmark_json(options_json))


def get_perf_benchmark_result() -> str:
    """Exposed on window as: window.getMatHudPerfBenchmarkResult()"""
    from testing.perf_benchmark import get_benchmark_result_json

    return str(get_benchmark_result_json())


_canvas: Optional[Canvas] = None
_explanation_mode: Optional[ExplanationMode] = None


def redraw_canvas() -> None:
    """Redraw the canvas, updating viewport dimensions.

    Exposed on window as: window.redrawMatHudCanvas()
    Called when the container is resized via the draggable separator.
    """
    global _canvas
    if _canvas is None:
        return

    # Update canvas dimensions from current viewport
    viewport = document["math-svg"].getBoundingClientRect()
    new_width = viewport.width
    new_height = viewport.height

    # Skip if dimensions haven't changed
    if new_width == _canvas.width and new_height == _canvas.height:
        return

    # Update canvas and coordinate mapper dimensions
    _canvas.width = new_width
    _canvas.height = new_height
    _canvas.coordinate_mapper.update_canvas_size(new_width, new_height)

    # Update Cartesian2Axis dimensions (it stores local copies from init)
    if _canvas.cartesian2axis is not None:
        _canvas.cartesian2axis.width = new_width
        _canvas.cartesian2axis.height = new_height

    # Update renderer surface size if available
    if _canvas.renderer is not None:
        primitives = getattr(_canvas.renderer, "_shared_primitives", None)
        if primitives is not None and hasattr(primitives, "resize_surface"):
            primitives.resize_surface(new_width, new_height)

    # Redraw the canvas
    _canvas.draw()
    if _explanation_mode is not None:
        _explanation_mode.resize(new_width, new_height)


def _start_canvas_backup(canvas: Canvas, ai_interface: AIInterface) -> None:
    """Restore the canvas from browser storage and back it up from now on (see canvas_backup_manager)."""
    try:
        backup = CanvasBackupManager(canvas, ai_interface.workspace_manager, tell=ai_interface.print_notice)
        backup.restore()
        backup.start()
    except Exception as e:
        print(f"Error starting the canvas backup: {e}")


def _start_parameters(canvas: Canvas) -> Optional[ParameterPanel]:
    """Own the parameter namespace, animate on requestAnimationFrame and show the slider panel; returns the panel."""
    manager = canvas.drawable_manager.parameter_manager
    manager.claim_namespace()
    manager.animator = ParameterAnimator(manager, canvas.draw)
    try:
        return ParameterPanel(manager, canvas).attach()
    except Exception as e:
        print(f"Error initializing the slider panel: {e}")
        return None


def _start_data_tab(canvas: Canvas, ai_interface: AIInterface) -> None:
    """Show the datasets in the Data tab, and take files and pasted tables."""
    manager = canvas.drawable_manager.dataset_manager

    def is_locked() -> bool:
        return bool(ai_interface.is_processing)

    def show_dataset(name: str) -> None:
        panel.choose(name)
        tabs.show_data()

    def tell(message: str, actions: Sequence[Tuple[str, Callable[[], None]]]) -> None:
        ai_interface.print_notice(message, actions)
        if tabs.is_data_shown:
            panel.note(message)

    try:
        tabs = ChatTabs().attach()
        panel = DataPanel(
            manager, canvas, is_locked, on_count=tabs.set_count, comma_locale=writes_decimal_comma()
        ).attach()
        intake = DataIntake(
            manager,
            document["chat-input"],
            is_locked,
            tell=tell,
            show_dataset=show_dataset,
            is_data_shown=lambda: tabs.is_data_shown,
        ).attach()
        ai_interface.connect_data_tab(tabs.show_chat, intake.add_files)
    except Exception as e:
        print(f"Error starting the Data tab: {e}")


def main() -> None:
    """Initialize the MatHud client-side application.

    Creates the mathematical canvas, AI interface, and event handling system.
    Automatically called when the Brython runtime loads this module.
    """
    global _ai_interface, _canvas, _explanation_mode, _math_symbol_input

    # Instantiate the canvas with current SVG viewport dimensions
    viewport = document["math-svg"].getBoundingClientRect()
    canvas = Canvas(viewport.width, viewport.height)
    _canvas = canvas

    # The page canvas's parameters are the ones expressions read; animations and sliders drive them
    slider_panel = _start_parameters(canvas)

    # Instantiate the AIInterface class to handle interactions with the AI backend
    _ai_interface = AIInterface(canvas)

    # Explanations are drawn on a stage over the canvas; see explanation/explanation_mode.py
    _explanation_mode = ExplanationMode(canvas, slider_panel)
    _ai_interface.connect_explanations(_explanation_mode)

    _start_data_tab(canvas, _ai_interface)

    # Bring back the canvas a reload or a closed window left behind, then keep mirroring it.
    _start_canvas_backup(canvas, _ai_interface)

    # Create event handler for user interactions (clicks, keyboard, etc.)
    CanvasEventHandler(canvas, _ai_interface)

    # Initialize command autocomplete for slash commands
    _ai_interface.initialize_autocomplete()

    # Math symbol palette, Alt shortcuts and \name completion for the chat input.
    # Attached after the slash autocomplete so its keydown handler sees events first.
    try:
        _math_symbol_input = MathSymbolInput.attach()
    except Exception as e:
        print(f"Error initializing math symbol input: {e}")

    # Initialize image attachment functionality
    _ai_interface.initialize_image_attachment()

    # Expose test runner globally for programmatic access
    # Usage: window.startMatHudTests() to begin, window.getMatHudTestResults() to poll
    window.startMatHudTests = start_tests
    window.getMatHudTestResults = get_test_results
    # Performance benchmark used by `python -m cli.main test perf`
    window.startMatHudPerfBenchmark = start_perf_benchmark
    window.getMatHudPerfBenchmarkResult = get_perf_benchmark_result

    # Expose canvas redraw for resize handling
    window.redrawMatHudCanvas = redraw_canvas
    # Expose state-comparison helper for debugging summary design.
    # Usage: window.compareCanvasState()
    window.compareCanvasState = _ai_interface.compare_canvas_state
    # Scenario-testing hooks (getMatHudCanvasState, runMatHudToolCalls, resetMatHudSession, ...)
    # used by `python -m cli.main test scenarios`; see scenario_hooks.py.
    ScenarioHooks(_ai_interface, _explanation_mode).register()


# Run the main function when the script loads
main()
