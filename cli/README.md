# MatHud CLI Module

Command-line interface for automating MatHud web application operations.

## Overview

The CLI module provides terminal-based control over the MatHud application, enabling:
- Server lifecycle management (start/stop/status)
- Automated test execution (server + client tests) and linting (ruff + mypy)
- Canvas operations via browser automation
- Workspace management
- AI chat interface
- Screenshot capture

## Installation

The CLI dependencies are included in the main `requirements.txt`:

```bash
pip install -r requirements.txt
```

Required packages:
- `click>=8.0.0` - CLI framework
- `webdriver-manager>=4.0.0` - Automatic ChromeDriver management
- `psutil>=5.9.0` - Cross-platform process management

`requirements-ci.txt` also includes them; it skips the text-to-speech stack, so it installs much faster for test-only environments.

Commands that launch Python (`server start`, `test server`, `test lint`, `--start-server`) use the interpreter in `./venv`. When `./venv` does not exist (for example in a git worktree), they fall back to the interpreter running the CLI.

## Usage

Run commands via Python module:

```bash
python -m cli.main [COMMAND] [OPTIONS]
```

Or if installed via pip (pyproject.toml entry point):

```bash
mathud [COMMAND] [OPTIONS]
```

## Commands

### Server Management

```bash
# Start server (background process)
python -m cli.main server start [--port PORT] [--no-wait]

# Check server status
python -m cli.main server status [--port PORT] [--json]

# Stop server
python -m cli.main server stop [--port PORT]
```

**Options:**
- `--port, -p`: Server port (default: 5000)
- `--no-wait`: Don't wait for server to be ready
- `--json`: Output status as JSON

### Desktop App

```bash
# Open MatHud in a native window with the server built in (closing the window stops it)
python -m cli.main desktop [--port PORT] [--browser] [--devtools] [--automation-port N]

# Drive a window opened with --automation-port N (default N: 9333)
python -m cli.main desktop prompt "TEXT" [--port N] [--model ID] [--provider local|openrouter] [--timeout S] [--max-requests N] [--json]
python -m cli.main desktop fit [--port N]
python -m cli.main desktop state [--port N] [--inspect]
python -m cli.main desktop screenshot [--port N] [-o FILE]
```

**Options:**
- `--port, -p`: Port to serve on (default: 5100, or a free port if 5100 is taken)
- `--browser`: Open MatHud in the default browser instead of a window
- `--devtools`: Enable the WebView developer tools
- `--automation-port N`: Off by default. Opens a Chrome DevTools Protocol endpoint on 127.0.0.1:N so the CLI can drive the window; while it is on, any program on the computer can control the window. Windows (Edge WebView2) only; Linux with pywebview's Qt backend is untested and macOS has no CDP endpoint. The window then uses its own WebView profile (`%LOCALAPPDATA%\MatHud\webview-automation`), so its local settings start fresh, and its own saved geometry; only one automation window can be open at a time. The window refuses to start when `WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS` (or `QTWEBENGINE_CHROMIUM_FLAGS`) mentions `remote-debugging` or `remote-allow-origins` anywhere (case-insensitive, quotes ignored), since such a switch could open another endpoint or let web pages connect; other arguments get the port added, and `WEBVIEW2_USER_DATA_FOLDER` is ignored.

Needs pywebview: `pip install -r requirements-desktop.txt`. Equivalent to `python mathud_desktop.py`.

**Driving the window:** `desktop prompt` sends TEXT through the window's chat as if typed there, waits for the turn and prints the reply, the tool calls and the turn metrics; the prompt, reply and canvas changes appear in the window. The prompt always names its model: `--model` must be listed under `--provider` in the app's `/api/available_models`; without `--model` the only local model is used (refused when there are none or several), never the window's current selection, which may be a paid model (the dropdown is put back to the user's choice after the prompt is sent). With `--provider openrouter` a warning is always printed, and the prompt is refused unless the app reports (`GET /api/automation_settings`) `TOOL_SEARCH_MODE=local` and `MATHUD_OPENROUTER_MAX_RETRIES=0`, since API tool searches and retries are paid requests no cap counts. A model the server lists but the dropdown lacks (the window opened before llama-server) makes the CLI refresh the window's model list once. Prompts are refused while images are attached in the window's chat input. Ctrl+C stops the turn in the window. After the turn the window is zoomed to its drawings (`--no-fit-view` skips it); `desktop fit` does that on demand. The fit is display only (no undo entry), and only these automation commands do it: in regular use the app never pans or zooms the canvas on its own. Inside `desktop`'s subcommands `--port` is the automation port, not the app's. The client uses `websocket-client`, which comes with selenium.

### Test Execution

```bash
# Run server-side pytest tests
python -m cli.main test server [TEST_PATH] [-k KEYWORD] [--with-auth]

# Run client-side Brython tests via headless Chrome
python -m cli.main test client [--port PORT] [--timeout SECONDS] [--start-server]

# Run all tests
python -m cli.main test all [--port PORT]

# Replay the agentic scenario catalogue (scenarios/*.json) in headless Chrome, no model
python -m cli.main test scenarios --mode replay [--smoke] [--tags TAG,...] [--ids ID|AREA,...] [--port PORT | --start-server] [--out DIR] [--json]
python -m cli.main test scenarios --dry-run            # validate the scenario files, print the plan
python -m cli.main test scenarios --regrade RESULTS    # re-check a results.json without a browser

# Live: send the prompts to a model (LocalAgent by default; OpenRouter only when asked, with a request cap)
python -m cli.main test scenarios --mode live [--smoke] [--models ID,...] [--repeats N] [--local-reasoning-effort LEVEL]
python -m cli.main test scenarios --mode live --provider openrouter --models ID [--max-requests N] [--dry-run]
python -m cli.main test scenarios --mode retrace RESULTS  # a live run's calls again, no model, to classify failures

# Attach: play replay or live runs in the open desktop window (mathud_desktop.py --automation-port N)
python -m cli.main test scenarios --mode live --attach-desktop N --ids GEO-01 [--pace S] [--yes]
python -m cli.main test scenarios --mode replay --attach-desktop N --smoke [--pace S] [--yes]

# Performance benchmark: rendering and expression timings in headless Chrome, median of --repeats runs
python -m cli.main test perf [--port PORT | --start-server] [--scene NAME ...] [--repeats N] [-o FILE] [--compare FILE] [--fail-on-slower]
```

**Options:**
- `--port, -p`: Server port (default: 5000)
- `--timeout, -t`: Test timeout in seconds (default: 1200; 3600 on ARM64)
- `--start-server`: Automatically start server if not running
- `--with-auth`: Enable authentication during tests
- `-k KEYWORD`: Run only tests matching keyword
- `--screenshot-output, -o`: Screenshot output path (default: `cli/output/test_results_<timestamp>.png`)
- `--no-screenshot`: Disable automatic screenshot capture

**Scenario tests:** known app bugs (`scenarios/known_bugs.json`) are expected failures (xfail) and a known check that passes is reported as "fixed? K<n>" (xpass); the command exits non-zero only on unexpected failures. `--start-server` gives the server a temporary workspace directory (`MATHUD_WORKSPACES_DIR`); against a running server, scenarios that use workspaces are skipped unless `--allow-workspace-writes` is given. Reports go to `logs/scenario_runs/<time>/`. Live mode starts its own server with the model-facing settings pinned (`--tool-exposure`, `--canvas-format`, `--canvas-budget`, `--tool-search-mode`, `--local-reasoning-effort`) and unused provider keys blanked, aborts unless every model is registered under its provider in `/api/available_models`, enforces `--turn-timeout` and `--turn-max-requests` per turn, retraces failing scenarios and classifies failures as app, model, nondeterministic, known or infra; it exits non-zero only on app or nondeterministic failures. See `documentation/development/agentic_scenario_testing.md`.

**Attach mode (`--attach-desktop N`):** the run drives the desktop window over CDP instead of starting a server and headless Chrome, so each scenario's reset, setup, prompts, canvas and replies play out in the window, with a pause of `--pace` seconds after each step (default 1.5 when attached, 0 otherwise). `--fit-view` (on by default when attached, `--no-fit-view` to turn off) zooms the window to the drawings after each graded step, so they are big enough to see; grading comes first, the grader takes the fitted canvas as the next step's baseline, scenarios that set or check the view are never fitted, and a live model sees the fitted view. It works with `--mode replay` and `--mode live`. Each scenario resets the window's canvas, undo history and chat (live: also the server conversation; replay resets the conversation once at the start), so the run always prints what it will do and asks first unless `--yes` is given. Ctrl+C stops the turn running in the window, and closing the window stops the run. The desktop app runs with your `.env`, so nothing can be pinned: `--tool-exposure`, `--canvas-format`, `--canvas-budget`, `--tool-search-mode` and `--local-reasoning-effort` are refused, and the run config and summary record `attached_desktop` and the settings left unpinned. The model guard still applies (every model listed under its provider in `/api/available_models`, an explicit model id on every message, the local provider by default; OpenRouter still needs `--models`, its request cap and `--dry-run` works, and is refused unless the app reports local tool search and no OpenRouter retries). Workspace scenarios are always skipped (`--allow-workspace-writes` is refused: the app's workspace directory is the user's), and while the run drives the window its workspace tools answer with an error, so neither a model nor a retrace can save, load or delete the user's workspaces; the block is lifted when the run ends (or the page reloads), and it is a lease the run renews, so if the CLI crashes or is killed the window lifts it by itself within about 90 s. A fitted step's record keeps the fitted view, so `--regrade` of an attached run grades it as the run did.

**Performance benchmark:** `test perf` runs `window.startMatHudPerfBenchmark` (`static/client/perf_benchmark.py`) on fixed scenes (`geometry`, `functions`, `parametric`, `areas`, `statistics`) and expression micro-benchmarks, and prints the median of each timing in milliseconds: per scene `first_draw` (the frame that builds every plan), `draw`, `pan` and `zoom` per warm frame, the renderer's plan phases over the warm frames (averages per build or apply event; `plan_build` includes the grid's `cartesian_plan_build`), and `build.<kind>` (creating one drawable of that kind inside one undo batch with drawing off, so without the redraw and undo snapshot a tool call adds; it times only a few drawables, so it is noisy); `expr.*` per call. Timings depend on the machine, so compare runs from the same machine: save one on main with `-o base.json`, then run the branch with `--compare base.json`. A metric is marked slower when it is over `--flag-ratio` (default 1.25) times the baseline and over `--min-delta-ms` (default 1.0) slower; `--fail-on-slower` exits 1 for them, except `build.*` and `first_draw`, which come from one event per run and are only marked as noisy. Saved runs record the commit (`git describe --dirty`), the options and whether a running server was reused, and a comparison warns when the options differ. With a server already running on the port, the command uses it and says so: stop it first when comparing checkouts. A reference run is in `documentation/development/performance/`.

**Note:** Client tests automatically capture a screenshot showing test results before the browser closes. Screenshots are saved to `cli/output/` by default.

### Linting

```bash
# Run ruff and mypy on the project
python -m cli.main test lint [--ruff-only | --mypy-only] [--fix] [-q]

# Install the pre-commit hook
python -m cli.main test lint --install-hook
```

**Options:**
- `--ruff-only`: Only run ruff, skip mypy
- `--mypy-only`: Only run mypy, skip ruff
- `--fix`: Apply ruff auto-fixes
- `-q, --quiet`: Decrease verbosity
- `--install-hook`: Copy `hooks/pre-commit` into the hooks directory reported by `git rev-parse --git-path hooks` (respects `core.hooksPath`)

**Pre-commit hook:** Runs `ruff check` on staged `.py` files and blocks the commit if it fails (bypass with `git commit --no-verify`). It uses `venv/` in the current checkout, or the main repository's `venv/` when committing from a linked git worktree, falling back to `python` on `PATH`. The installed hook is a copy, so re-run `--install-hook` (it works from the main checkout or a linked worktree) after `hooks/pre-commit` changes.

### Canvas Operations

```bash
# Clear canvas
python -m cli.main canvas clear [--port PORT]

# Reset view (zoom/offset)
python -m cli.main canvas reset [--port PORT]

# Zoom in/out
python -m cli.main canvas zoom [--in|--out|--factor FLOAT] [--port PORT]

# Undo/Redo
python -m cli.main canvas undo [--port PORT]
python -m cli.main canvas redo [--port PORT]

# Get canvas state as JSON (--inspect adds colours, undo depth, grid visibility and cached values)
python -m cli.main canvas state [--port PORT] [--pretty] [--inspect]

# Execute FunctionRegistry function
python -m cli.main canvas exec FUNCTION_NAME [--args JSON] [--port PORT]
```

These commands are one-shot: each opens its own fresh headless page, so it starts from an empty canvas and cannot reach the canvas in your browser (`canvas undo` on a fresh page says so instead of pretending there was nothing to undo). They go through the app's scenario hooks (`getMatHudCanvasState`, `runMatHudToolCalls`), so `exec` runs a tool exactly as a model's tool call runs and prints its result.

**Examples:**
```bash
python -m cli.main canvas exec create_point --args '{"x": 5, "y": 3, "name": "A"}'
python -m cli.main canvas exec draw_function --args '{"function_string": "x^2", "name": "f", "left_bound": -5, "right_bound": 5}'
```

### Workspace Management

```bash
# List workspaces
python -m cli.main workspace list [--port PORT] [--json]

# Save workspace
python -m cli.main workspace save NAME [--port PORT]

# Load workspace
python -m cli.main workspace load NAME [--port PORT] [--json]

# Delete workspace
python -m cli.main workspace delete NAME [--port PORT] [-y]
```

`workspace delete` sends a JSON POST to `/delete_workspace`; the server moves the file to `workspaces/.trash/` rather than removing it.

### AI Chat

```bash
# Send message (streaming)
python -m cli.main chat send "MESSAGE" [--port PORT] [--model MODEL] [--vision]

# Send message (non-streaming)
python -m cli.main chat send "MESSAGE" --no-stream [--json]

# Start new conversation
python -m cli.main chat new [--port PORT]
```

**Options:**
- `--model, -m`: AI model (e.g., gpt-6-sol, claude-sonnet-5)
- `--vision, -v`: Set `use_vision` (the snapshot is captured by the browser UI, so CLI-sent messages carry no image)
- `--no-stream`: Wait for complete response
- `--json`: Output as JSON

### Screenshot Capture

```bash
# Capture full page (default output: cli/output/screenshot_<timestamp>.png)
python -m cli.main screenshot capture [--port PORT]

# Capture with custom output path
python -m cli.main screenshot capture -o path/to/file.png

# Capture canvas only
python -m cli.main screenshot capture --canvas-only

# Custom viewport size
python -m cli.main screenshot capture --width 2560 --height 1440
```

**Options:**
- `--output, -o`: Output file path (default: `cli/output/screenshot_<timestamp>.png`)
- `--canvas-only`: Capture only the canvas area
- `--width, -w`: Viewport width (default: 1920)
- `--height, -h`: Viewport height (default: 1080)
- `--wait`: Seconds to wait after page load (default: 0.5)

## Module Structure

```
cli/
├── __init__.py      # Package initialization
├── config.py        # Configuration constants
├── main.py          # CLI entry point (Click groups)
├── server.py        # ServerManager class + commands
├── browser.py       # BrowserAutomation class (Selenium/Chrome)
├── tests.py         # Test execution commands
├── canvas.py        # Canvas operation commands
├── workspace.py     # Workspace management commands
├── chat.py          # AI chat interface commands
├── screenshot.py    # Screenshot capture commands
├── output/          # Generated files directory
│   └── .gitkeep
└── README.md        # This file
```

## Architecture

### Server Management (`server.py`)

- `ServerManager` class handles Flask server lifecycle
- Background process spawning with PID tracking (`.mathud_server.pid`)
- Health checks via HTTP requests to `/auth_status`
- Shutdown stops the whole process tree: SIGINT to the server's process group (Unix) or terminate to every descendant (Windows, where a venv `python.exe` is a launcher whose child is the real server), then a kill after 10 seconds
- After shutdown, waits for the port to be free and reports a listener still on it (without killing it)
- Servers run with `MATHUD_NON_DEBUG=1` and without inherited Werkzeug reloader variables, so no reloader child is spawned

### Browser Automation (`browser.py`)

- `BrowserAutomation` class wraps Selenium WebDriver
- Headless Chrome with automatic ChromeDriver management
- JavaScript execution for canvas interaction
- Configurable viewport size and timeouts
- Methods: `setup()`, `navigate_to_app()`, `wait_for_app_ready()`, `execute_js()`, `capture_screenshot()`

### Test Execution (`tests.py`)

- Server tests: Wraps pytest with proper environment (PYTHONPATH, REQUIRE_AUTH)
- Client tests:
  1. Navigates to app via headless Chrome
  2. Waits for `window.startMatHudTests` to be available
  3. Calls `window.startMatHudTests()` to begin
  4. Polls `window.getMatHudTestResults()` until complete or timeout (the suite yields to the browser between test classes; a poll that hits a long class times out after 30 s and is repeated, and five such polls in a row end the run as an error)
- Linting: Runs `ruff check .` and `mypy` with the venv interpreter (or the running interpreter when `./venv` is missing); `--install-hook` copies `hooks/pre-commit` into the git hooks directory (resolved via `git rev-parse --git-path hooks`)

## Configuration

Edit `cli/config.py` to customize:

```python
DEFAULT_PORT = 5000                    # Default server port
HEALTH_CHECK_TIMEOUT = 5               # HTTP request timeout (seconds)
HEALTH_CHECK_RETRIES = 60              # Max retries when starting server
BROWSER_WAIT_TIMEOUT = 60              # Browser element wait timeout
APP_READY_TIMEOUT = 30                 # Wait for app initialization
CLIENT_TEST_TIMEOUT = 1200             # Client test max duration
DEFAULT_VIEWPORT_WIDTH = 1920          # Screenshot viewport width
DEFAULT_VIEWPORT_HEIGHT = 1080         # Screenshot viewport height
```

## Output Directory

Generated files (screenshots, etc.) are saved to `cli/output/` by default.

This directory is:
- Git-ignored (except `.gitkeep`)
- Auto-created on first use
- Used by screenshot commands when no output path specified

## Notes

### Stateless Browser Sessions

Each canvas/screenshot command creates a new browser session. Operations are not persisted between commands. For complex workflows, use:
- Workspace save/load to persist state
- The web UI directly for interactive work

### Headless Browser Limitations

Some tests may fail in headless mode:
- Vision toggle tests
- File picker tests
- Tests requiring user interaction

### Windows Compatibility

The CLI is tested on Windows with:
- PowerShell and Git Bash
- Python 3.11+
- Chrome browser installed

Output piped or redirected on Windows uses the locale code page (e.g. cp1252). Characters it cannot encode, such as "≈" in a model reply, print as "?" instead of stopping the command; set `PYTHONIOENCODING=utf-8` to keep them.

## Examples

### Quick Test Workflow

```bash
# Start server, run tests, stop server
python -m cli.main server start --port 5007
python -m cli.main test client --port 5007
python -m cli.main server stop --port 5007
```

### Canvas Automation

```bash
python -m cli.main server start --port 5007
python -m cli.main canvas clear --port 5007
python -m cli.main canvas exec create_point --args '{"x": 0, "y": 0, "name": "Origin"}'
python -m cli.main canvas exec create_point --args '{"x": 5, "y": 5, "name": "A"}'
python -m cli.main screenshot capture --port 5007
python -m cli.main server stop --port 5007
```

### Workspace Management

```bash
python -m cli.main workspace list --port 5007
python -m cli.main workspace load MyProject --port 5007
python -m cli.main screenshot capture -o my_project.png --port 5007
```

## Unit Tests

The CLI module has comprehensive unit tests in `server_tests/test_cli/`:

```
server_tests/test_cli/
├── __init__.py
├── test_config.py      # Configuration constants tests
├── test_server.py      # ServerManager class tests
├── test_browser.py     # BrowserAutomation class tests
├── test_commands.py    # Click command tests
└── test_screenshot.py  # Screenshot utility tests
```

### Running CLI Tests

```bash
# Run all CLI tests
python -m pytest server_tests/test_cli/ -v

# Run specific test file
python -m pytest server_tests/test_cli/test_server.py -v

# Run with coverage
python -m pytest server_tests/test_cli/ --cov=cli
```

### Test Coverage

- **88 tests** covering:
  - Configuration validation
  - Server lifecycle (start/stop/status)
  - Browser automation (setup, cleanup, navigation, JS execution)
  - Screenshot capture
  - Click command behavior
  - Error handling

## Known Limitations

1. **Stateless Sessions**: Each command opens a fresh browser - state is not preserved
2. **Headless Restrictions**: Vision toggle and file picker tests fail in headless mode
3. **Server Startup Time**: May need 60+ seconds on slower systems (configurable via `HEALTH_CHECK_RETRIES`)
