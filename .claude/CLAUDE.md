# MatHud Project Overview

## Purpose
MatHud pairs a canvas with an AI assistant so users can sketch geometric scenes, analyze mathematically, and iterate quickly inside a single workspace.

## Vision
The long-term goal is a mathematical heads-up display: an AI that looks at a real situation, models it mathematically and explains it by voice and with drawings over what the user sees, on smart glasses or in VR, in 3D as well as 2D. This repository is the prototype and foundation (desktop and web now; Android is the next platform, then glasses and VR; 3D comes to this app first) and may be rewritten in another stack, so keep the parts that must carry over clean and stack-independent. Scope is practical math grown from the scientific graphing calculator tradition plus what real-world problems need, not every advanced field (see the scope rule in the Roadmap's Direction). Parts to keep stack-independent: the AI-first operating model, the tool contract, math-only drawable models, the scene state shared by user and model, checked math, the saved-state schema and the scenario catalogue (see `documentation/Project Architecture.txt`, "Vision and the Role of This Codebase", and `documentation/Roadmap.md`, "The path to the HUD").

## AI-First Product Direction
1. Primary UX is conversational: users tell the AI what they want; AI executes tool workflows.
2. HUD canvas is the output and inspection surface for AI actions, not the primary control channel.
3. Direct gesture interactions are optional accelerators and should not be required to complete core tasks.
4. New features should improve intent resolution, deterministic execution, and explainable AI actions tied to canvas state.

## Architecture at a Glance
1. Frontend: HTML plus Brython (`static/client/`) render the canvas, manage UI flows, and execute client tests inside the browser.
2. Backend: Flask (`app.py`, `server/`) exposes HTTP routes, workspace persistence, and AI provider calls (OpenAI, Anthropic, OpenRouter, local).
3. AI and vision: `server/functions_definitions.py` lists the callable tools (defined in `server/tool_definitions/`); with vision on, the browser captures the canvas (`static/client/chat/canvas_snapshot.py`) and sends it with the prompt as `canvas_snapshot`.
   Providers live in `server/providers/`; `server/providers/local/` holds LocalAgent, which serves whatever model a local llama-server reports from `/v1/models`.
4. Math tooling: SymPy on the server provides symbolic algebra (`server/sympy_cas.py`), math.js handles numeric evaluation and checks, and MathJax renders LaTeX.

## Core Capabilities
1. Canvas control: reset, clear, undo, redo, zoom, grid toggles, and math-bounds fitting.
2. Geometry primitives: create, edit, and relate points, segments, vectors, triangles, rectangles, circles, ellipses, and angles; plot functions, piecewise functions, parametric curves, polar curves r(θ) (`draw_polar_function`), sequences u(n) (`plot_sequence`, explicit or recursive in u(n-1), u(n-2)) and cobweb diagrams of iterations x → g(x) (`plot_cobweb`, which says whether the orbit settles on a fixed point or cycle); parameters with sliders (`set_parameter`, `animate_parameter`, `delete_parameter`) that functions, curves, point coordinates and circle radii read and follow; implicit curves F(x, y) = 0 (`draw_implicit_curve`); shade where inequalities in x and y hold (`shade_inequality`).
3. Mathematics: evaluate expressions, solve equations and inequalities (optionally on an interval), differentiate, integrate, check the steps of a derivation (`check_steps`), measure the arc length of functions, parametric and polar curves and plotted curves by name (`arc_length`), give Taylor polynomials (`taylor_polynomial`), partial fractions (`expand` with a variable) and closed forms of sums (`simplify` of `summation(term, k, a, b)`), work with complex numbers, and run statistical routines.
4. Graph theory: create graphs, trees, DAGs; run analyses (shortest path, MST, topological sort, BFS/DFS).
5. Statistics: plot probability distributions (normal, uniform, exponential, t, χ², F, binomial, Poisson, geometric; shaded ranges report their probability), bar charts, histograms (`plot_histogram`), box plots (`plot_box`) and scatter plots (`plot_scatter`); compute probabilities, tails, quantiles and moments of a distribution (`compute_distribution`); run hypothesis tests (`hypothesis_test`: z, t, two-sample, paired, proportions), confidence intervals (`confidence_interval`) and χ² tests (`chi_squared_test`); fit regressions (`fit_regression`: seven fixed models, or `model_type` custom with a model such as `a*exp(-b*x)*cos(c*x) + d`, whose fitted constants become parameters; every fit reports R², RMSE and residuals); compute descriptive statistics (mean, median, mode, quartiles, etc.).
6. Workspace operations: save, load, list, delete, import, and export named workspaces.

## Key References
1. `server/tool_definitions/` defines every callable tool and its parameters (90+), one file per category; `server/functions_definitions.py` lists them in the order providers get them.
2. `documentation/Project Architecture.txt` - deep dive into system design.
3. `documentation/Example Prompts.txt` - curated prompts for common workflows.

---

# Environment Setup

## Prerequisites
1. Python 3.11+.
2. An API key for at least one provider: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `OPENROUTER_API_KEY` (local providers need none).

## Setup Steps
1. Clone the repository and create a virtual environment: `python -m venv venv`
2. Activate the environment:
   - Windows (PowerShell): `.\venv\Scripts\Activate.ps1`
   - macOS/Linux: `source venv/bin/activate`
3. Install dependencies: `pip install -r requirements.txt`
4. Provide credentials by setting `OPENAI_API_KEY` in your shell or by creating `.env` in the project root.

## Configuration (.env)
```env
OPENAI_API_KEY=sk-...
AUTH_PIN=123456            # Optional: access code when auth is enabled
REQUIRE_AUTH=true          # Force authentication in local development
PORT=5000                  # Set by hosting platforms to indicate deployed mode
SECRET_KEY=override-me     # Optional: otherwise random key generated per launch
TOOL_SEARCH_MODE=hybrid    # Tool discovery: local | api | hybrid (default: hybrid)
LOCAL_AGENT_BASE_URL=http://127.0.0.1:8080  # LocalAgent llama-server (default shown)
MATHUD_LOCAL_REASONING_EFFORT=medium  # LocalAgent chat_template_kwargs.reasoning_effort: low|medium|high|xhigh|max; unset = medium; default = omit the field
MATHUD_TOOL_EXPOSURE=search  # search: search_tools + essentials up front (default) | full: every tool
MATHUD_CANVAS_FORMAT=text    # Canvas in prompts: text (default) | min_json | json (legacy prompt JSON)
MATHUD_CANVAS_BUDGET_TOKENS= # Canvas block cap; default 4000 (cloud) / 1500 (local), 0 = unlimited
```

## Running the App
1. Launch: `python app.py`
2. Open `http://127.0.0.1:5000/` in a browser (Chrome, Firefox, or Edge).
3. Stop with `Ctrl+C`.

### Desktop Window
`python mathud_desktop.py` (or `python -m cli.main desktop`) serves the app on localhost in a background thread and opens it in a native pywebview window titled "MatHud" (Edge WebView2 on Windows); closing the window stops the server.
1. pywebview is optional: `pip install -r requirements-desktop.txt`. Without it the launcher prints that command and offers the browser instead.
2. `--port N` picks the port (default 5100, falling back to a free port), `--browser` opens the default browser instead of a window, `--devtools` enables the WebView inspector.
3. Debug mode is off and no WebDriver starts. Window geometry and WebView storage live in the per-user data dir (`%LOCALAPPDATA%\MatHud` on Windows).
4. Kokoro TTS is imported on the first `/api/tts` request, not at startup (startup only checks the packages are installed).
5. Server tests for the launcher (`server_tests/test_mathud_desktop.py`) fake pywebview; they never open a window.
6. `--automation-port [N]` (off by default; N defaults to 9333) opens a Chrome DevTools Protocol endpoint on 127.0.0.1:N through pywebview's `REMOTE_DEBUGGING_PORT` setting, and prints a warning: any local program can then control the window. Windows (Edge WebView2) only; Linux needs the Qt backend (untested); macOS and GTK have no CDP. Such a window uses its own WebView profile (`webview-automation`), because WebView2 shares one browser process, and its debugging port, per profile; a second automation window is refused (profile lock), and it keeps its own geometry file. It refuses to start when `WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS` (or `QTWEBENGINE_CHROMIUM_FLAGS`) mentions `remote-debugging` or `remote-allow-origins` anywhere (case-insensitive, quotes ignored), otherwise adds the port to it, and it ignores `WEBVIEW2_USER_DATA_FOLDER`.

### Driving the desktop app
`cli/cdp.py` is a small CDP client (`websocket-client`, which selenium brings) that finds the app's page through `http://127.0.0.1:N/json`, runs JavaScript with `Runtime.evaluate` and takes screenshots; `CDPBrowser` implements the same `AppBrowser` interface (`cli/browser_backend.py`) as the headless Selenium backend.
1. `python -m cli.main desktop prompt "TEXT" --port N [--model ID]` sends a prompt through the window's chat, waits for the turn and prints the reply, tool calls and turn metrics. It always names its model: without `--model` it uses the only local model and refuses when there are several, never the window's selection.
2. `python -m cli.main desktop state` / `desktop screenshot` read the window's canvas or save a PNG; `desktop fit` zooms the window to its drawings (`fitMatHudView`, display only, no undo entry), and `desktop prompt` does so after its turn unless `--no-fit-view`. Only these automation paths and attach mode fit the view: in regular use the app never pans or zooms the canvas on its own, so never call the fit from UI or AI-turn code.
3. `python -m cli.main test scenarios --mode live|replay --attach-desktop N` plays scenarios in the window (`--pace`, default 1.5 s per step; `--fit-view`, on by default, zooms to the drawings after each graded step and rebases the grader's baseline, except in scenarios that set or check the view). It resets the window's canvas and chat, so it always prints what it will do and asks first unless `--yes`; nothing is pinned (the app's `.env` applies, pin options are refused); workspace scenarios are always skipped (`--allow-workspace-writes` is refused) and the window's workspace tools answer with an error while the run drives it (`setMatHudAutomationGuards`, a 90 s lease the run renews, so a killed CLI cannot leave it on); fitted step records keep `fitted_view` so `--regrade` matches the run; Ctrl+C stops the window's turn; closing the window stops the run.
4. A paid provider (`--provider openrouter`, in `desktop prompt` and attach mode) is refused unless the app reports, through `GET /api/automation_settings`, `TOOL_SEARCH_MODE=local` and `MATHUD_OPENROUTER_MAX_RETRIES=0`: API tool searches and retries are paid requests no cap counts. If a model the server lists is missing from the window's dropdown (the window opened before llama-server), the CLI refreshes the list once (`window.refreshMatHudModels()`).
5. When testing it yourself, start your own window on free ports (e.g. `--port 5110 --automation-port 9301`) with `LOCALAPPDATA` pointed at a scratch directory, so the user's window geometry and WebView profile are untouched; never attach to a window you did not start. The window loads `.env`, so for a run that must not reach a paid provider also set `OPENAI_API_KEY=`, `ANTHROPIC_API_KEY=`, `OPENROUTER_API_KEY=` (empty values win over `.env`), `TOOL_SEARCH_MODE=local` and `MATHUD_WORKSPACES_DIR` to a scratch directory in its environment.

### Running on a Specific Port
If port 5000 is stale or occupied, start on a different port (e.g., 5004):
```bash
python app.py --port 5004
```
Then navigate to `http://127.0.0.1:5004/` in the browser.

## Cloud Sessions (Claude Code on the web)
1. The cloud environment's setup script installs `requirements-ci.txt` into `/opt/mathud-venv`, outside the repo, so the environment cache keeps it across the fresh clone each session gets.
2. A SessionStart hook in `.claude/settings.json` runs `scripts/cloud_session_start.sh` when `CLAUDE_CODE_REMOTE` is `true`; locally it does nothing. The script links `venv` to `/opt/mathud-venv`, because the CLI runs the app with `./venv/bin/python`, and adds each sandbox proxy CA in `/root/.ccr/agent-proxy-ca.crt` to Chrome's certificate store (`~/.pki/nssdb`) so headless Chrome trusts HTTPS through the sandbox proxy (the page itself loads its libraries from `static/vendor/`).
3. If `venv` is missing in a cloud session, check that `/opt/mathud-venv/bin/python` exists; the setup script may have failed.
4. If client tests fail with `net::ERR_CERT_AUTHORITY_INVALID` in the browser console, Chrome does not trust the proxy: `certutil -d sql:$HOME/.pki/nssdb -L` should list the proxy CAs with `C,,` trust, under any name (the platform may add them as `ccr-agent-proxy*` before the hook's `mathud-agent-proxy-N`). If none are listed, check that `certutil` is installed (`libnss3-tools`, from the setup script).

---

# MatHud Project Structure

## Repository Layout
1. `app.py`: Flask entry point and WSGI hookup.
2. `server/`: Backend Python modules.
3. `static/`: What the browser loads: the Brython client (`client/`), styles and vendored libraries.
4. `templates/`: HTML shells that load Brython and bootstrap the UI.
5. `workspaces/`: Saved user state as JSON.
6. `server_tests/`: Backend pytest suites.
7. `documentation/`: `Project Architecture.txt`, `Example Prompts.txt`, `Roadmap.md` and design notes.
8. `logs/`: Application log output (rotated by `log_manager.py`, which keeps the newest 50 session logs).

## Backend Highlights (`server/`)
1. `app_manager.py` builds the app; `routes/` has one module per topic (`messages.py` for the two chat routes, with `message_request.py`, `message_turn.py` and `reply_stream.py`; `conversation.py`, `workspaces.py`, `auth.py`, `cas.py`, ...), registered on the app by `register_routes`, not through blueprints, so `url_for` names stay plain. They reach the provider layer: `openai_api_base.py` (what every provider shares), `openai_completions_api.py` / `openai_responses_api.py`, and `providers/` (Anthropic, OpenRouter, local). Each provider instance has its own parts from `conversation/`: a `Conversation` (messages and turns), a `ToolSet` (which tools are loaded), `CanvasSettings`, a `UserMessageBuilder` and a `ToolResultWriter`. The base class runs every request; a provider implements `_read_stream`, which feeds a `StreamedReply` (`replies/`) and returns a `ReplyOutcome`, and `_request_whole_reply` / `_store_choice` for replies that are not streamed.
2. `functions_definitions.py` and `tool_definitions/` (the tools), `tool_argument_validator.py` (checks and converts every tool call's arguments against their schemas) and `ai_model.py` define the function-call surface exposed to every provider.
3. Vision snapshots are captured in the browser (`static/client/chat/canvas_snapshot.py`) and travel in the prompt JSON; `routes/message_request.py` only checks their form and size.
4. `workspace_manager.py` and `log_manager.py` handle persistence and auditing.
5. `config.py` centralizes server-side constants (workspace dirs, schema version, request and image size caps).
6. `env_config.py` provides shared environment variable loading, replacing duplicated `load_dotenv` patterns.
7. `provider_lookup.py` finds the provider instance for a model and all that keep a conversation; `tool_loading.py` runs `search_tools` calls, loads the tools they find and drops calls to tools that are not loaded. `tool_search/` ranks the tools for a query: `local_search.py` scores the words, then the rules in `intents/` (one file per topic) run in the order of `intents/rules.py`, which is behaviour.
8. `canvas_state_formatter.py` renders the canvas for the model: a compact text block in each user message, `[canvas changes]` after tool batches, and `get_current_canvas_state` results (see `documentation/development/canvas_prompt_summary_rollout.md`).
9. `sympy_cas.py` and `sympy_engine.py` are the server's CAS engine (`POST /api/cas`): a safe `ast` parser and SymPy's limit, integrate, solve (roots, or the roots in an interval), solve_inequality, simplify, derive, equivalent (whether two expressions are equal, for `check_steps`), taylor, apart (partial fractions) and summation (closed forms of sums), run in a worker process killed after 6 s. Every number in a response is text (Brython's `json.loads` cannot read a float's exponent). It is the only symbolic engine: the client (`static/client/utils/cas/sympy_client.py`) asks it, and without SymPy the symbolic tools give an error while definite integrals, limits, `solve` (`utils/cas/numeric_equations.py`, built on the sign chart) and systems answer numerically. Every result is checked numerically in the browser (`utils/cas/symbolic_checks.py`; inequality solution sets by `utils/cas/real_sets.py`, whose numeric sign chart answers when SymPy cannot, see `utils/cas/inequality_solver.py`). `check_steps` (`utils/cas/step_checker.py`) checks each step of a derivation numerically in every variable (`utils/cas/equivalence.py`) and asks SymPy's equivalent only for the pairs that check cannot call equivalent. `taylor_polynomial` (`utils/cas/taylor.py`), `expand` with a variable (`utils/cas/partial_fractions.py`) and sums in `simplify` (`utils/cas/closed_form_sums.py`) need SymPy (without it, numeric bounds are summed term by term); their results are checked by `utils/cas/series_checks.py` and `utils/cas/equivalence.py`.
10. `response_metrics.py` measures every model request (time to first token, latency, tokens/s, prompt/completion/cached tokens, llama-server `timings`); providers attach the record to the final stream event as `metrics` and `log_manager.py` logs it as a `response_metrics {...}` JSON line.

## Client Highlights (`static/client/`)
1. `main.py` bootstraps Brython and registers managers.
2. `view/canvas.py`, `view/canvas_event_handler.py`, and `managers/` orchestrate SVG drawing, selection, undo, and edit policies.
3. `drawables/` contains shape classes (point, segment, vector, triangle, rectangle, circle, ellipse, angle, etc.).
4. `chat/ai_interface.py` orchestrates AI communication and request building, delegating to five extracted managers.
5. `chat/chat_ui_manager.py` handles message rendering, streaming display, and markdown parsing.
6. `chat/message_menu_manager.py` manages context menus, clipboard, and raw text storage.
7. `chat/tool_call_log_manager.py` provides tool call visualization and state tracking.
8. `chat/image_attachment_manager.py` manages the file picker, preview, and image modal.
9. `chat/tts_ui_manager.py` controls text-to-speech UI (read aloud, voice settings).
10. `tools/process_function_calls.py` and `tools/result_processor.py` coordinate tool execution and result handling.
11. `expressions/expression_evaluator.py`, `expressions/expression_validator.py`, and `tools/result_validator.py` provide math parsing, validation, and error messaging; `expressions/expression_functions.py` is the one table of functions expressions may call; `expressions/compiled_expression.py` (`compile_expression(text, variables, functions)`) compiles an expression once and binds it to named variables (x, t, θ, k, or x and y), and `substitute_variable` shifts one by whole tokens.
12. `managers/base_drawable_manager.py` provides a shared base for all drawable managers.
13. `rendering/base_telemetry.py` provides a shared telemetry base for renderers.
14. `client_tests/` plus `testing/test_runner.py` implement the Brython test harness (register new tests in `client_tests/tests.py`).
15. `chat/turn_metrics.py` aggregates per-request metrics into per-turn summaries (chat footer under the final answer; `window.getMatHudLastTurnMetrics()` / `window.getMatHudTurnMetricsHistory()` return them as JSON strings for benchmarks).
16. `tools/json_safe.py` converts tool results to plain JSON data (`to_json_safe`, `is_json_plain`) before they are sent back to the model; a failed Brython `json.dumps` breaks later dumps of the same objects ("Circular reference detected").
17. `workspace/canvas_backup_manager.py` mirrors the canvas (workspace-shaped state plus the view) to `localStorage` after draws and on page hide, and `main.py` restores it on page load, so a reload keeps the canvas (not the chat).
18. `managers/plot_kinds.py` (`PLOT_KINDS`) has one row per plot class (saved bucket, builder, `StatisticsManager` materialize and delete methods, derived bars); the workspace restore, `delete_plot`, plot lookup and Canvas bar pruning loop over it. The data plots (`HistogramPlot`, `BoxPlot`, `ScatterPlot`, base `drawables/data_plot.py`) draw themselves through `_HELPERS`, keep their data as tuples and give renderers a fixed `render_signature()`; their tools live in `managers/data_plot_manager.py`. `utils/statistics/distributions.py` (`DISTRIBUTIONS`, `get_distribution`) has one `DistributionSpec` per `distribution_type` (parameter parsing, pdf, cdf, tails, quantile, moments, pdf expression for continuous types, default bounds) over `utils/statistics/special_functions.py`; `distribution_tool.py` is the `compute_distribution` tool and `distribution_plot.py` the plot range, bars per value and shaded probability. `inference_tool.py` holds the `hypothesis_test`, `confidence_interval` and `chi_squared_test` tools over `inference_samples.py` (sample parsing and refusals), `inference_setup.py` (estimate, standard error and df per type, shared by tests and intervals), `hypothesis_tests.py`, `confidence_intervals.py` and `chi_squared_tests.py`; their tails come from `DISTRIBUTIONS`.

---

# Cross-Cutting Guidelines

1. Keep backend-only Python in `server/` and browser-only Brython modules in `static/client/`.
2. Favor small, single-purpose classes (managers encapsulate behavior, drawables encapsulate geometry).
3. Favor small, easily readable public methods which use clearly named private methods to keep code structured in logical units.
4. Register new Brython tests and use the browser-based runner for anything importing `from browser import ...`.
5. Follow snake_case for modules and functions, PascalCase for classes, and UPPER_SNAKE_CASE for constants.

## Static Typing Guidelines
- Type checking uses `mypy` with configuration in `mypy.ini`.
- New modules should enable postponed evaluation: `from __future__ import annotations` beneath the module docstring.
- Prefer precise return types and explicit `-> None` annotations.
- Replace dynamic dicts with `TypedDict`, `Protocol`, or dataclasses where practical.
- When Brython-only modules require stubs, place them in `static/client/typing/` and register via `mypy_path`.

## Code Quality
- Run linting at the end of every editing cycle before committing.
- Use mypy on modified server-side files: `python -m mypy <files>`
- Note: Brython files (`static/client/`) cannot be checked with mypy due to browser imports.

---

# Brython Environment Context

## What is Brython?
**Brython** (Python in the browser) - Python runs in the browser, NOT server-side Python. This is critical for understanding the development environment and testing approach.

## Key Brython Concepts
1. `from browser import document, window, html, svg` pulls Brython DOM helpers.
2. Client-side Python lives in `static/client/` and executes in the browser.
3. Brython-only modules are unavailable to plain CPython tests.
4. A bare annotation (no value) whose type runs over several lines breaks Brython: the module fails with "Invalid string length" and the app does not load. Name the type with an alias instead. Brython also keeps bound methods on the instance: a method assigned over one that was already read is never called.
5. Brython transpiles Python to JavaScript at runtime. It is served from `static/vendor/` (with math.js, MathJax and the Inter font), not from a CDN, so the app works offline; versions and SHA-256 hashes are pinned in `scripts/vendor_js_libs.py` (`--check` verifies the files, `server_tests/test_vendored_libs.py` enforces no external URLs in `templates/`).

---

# Rendering Architecture

## Renderer Selection
`static/client/rendering/factory.create_renderer` builds a preference chain (`canvas2d` → `svg`) and instantiates the first backend that succeeds. Each renderer module is imported only when it is attempted.

## Renderers
1. **Canvas2DRenderer** (`canvas2d_renderer.py`): Targets a Canvas 2D context and draws all shapes and labels. Sizes its bitmap by `devicePixelRatio` for sharp output on HiDPI screens while drawing in CSS pixels. Long polylines are traced by the JavaScript helpers in `static/canvas2d_paths.js` (loaded by `templates/index.html`), with a pure-Python fallback. Supports optional offscreen compositing via `_use_layer_compositing`.
2. **SvgRenderer** (`svg_renderer.py`): Fallback renderer, frozen (keep it working, no new features). Maintains plan caches for grid and drawables. Prunes unused DOM groups between frames. The `#math-svg` element stays in the DOM as the pointer-event surface for every renderer.

## Shared Components
- `shared_drawable_renderers.py`: Drawing helpers that coordinate metadata emission for labels.
- `style_manager.get_renderer_style()`: Returns cloned dictionaries so callers cannot mutate global defaults.
- `cached_render_plan.py`: Owns `OptimizedPrimitivePlan` type used by every renderer.
- Primitive adapters translate plan commands into backend-specific APIs.

## Feature Flags (Diagnostics)
- `window.MatHudCanvas2DOffscreen` or `localStorage["mathud.canvas2d.offscreen"]` - enables Canvas2D layer compositing.
- `window.MatHudSvgOffscreen` or `localStorage["mathud.svg.offscreen"]` - toggles SVG offscreen staging.

## DOM Layering
Surfaces are layered inside `#math-container`: Canvas2D (z-index 10) above the SVG base layer, which receives pointer events.

---

# Testing Environment

## Testing Split
1. **Pure Python tests** (regular `pytest`): `test_markdown_parser.py`, `test_expression_validator.py`, `test_math_functions.py`, and server-side Flask route suites.
2. **Brython-dependent tests** (browser runner): `test_canvas.py`, geometry suites such as `test_angle.py` or `test_point.py`, any `test_drawable_*.py`, and every module that imports `from browser import ...`.

> **MANDATORY — Fixture registration:** whenever you add a new client test file under `static/client/client_tests/`, you **must** perform both steps below or the tests will be silently skipped:
> 1. **Import** the `Test*` class at the top of `static/client/client_tests/tests.py` (alongside the other imports).
> 2. **Append** it to the list returned by `_get_test_cases()` in the same file.
>
> Without both steps the Brython runner will never execute the new tests.

## Running Tests
- **Server tests**: `python -m cli.main test server` (or `python run_server_tests.py`)
- **Client tests (CLI)**: `python -m cli.main test client --port PORT` (preferred for iteration)
- **Client tests (UI)**: Click **Run Tests** in the UI or ask the assistant to "run tests"
- **Single pytest file**: `python -m pytest path/to/test.py`
- **Performance benchmark**: `python -m cli.main test perf --start-server -o base.json` on main, then `--compare base.json` on a branch, for changes to rendering, expression evaluation or drawable creation (timings are machine-specific; see `cli/README.md`)
- **Provider keys**: server tests blank provider API keys (including ones from `.env`) unless `MATHUD_LIVE_TESTS=1` is set in the shell; live tests make paid API calls. The guard lives in `server_tests/conftest.py` and applies only under pytest: running a test file directly (`python file.py`) bypasses it.

## Running Client Tests via CLI (Recommended)
The CLI provides the fastest iteration loop for development:

```bash
# Start server once
python -m cli.main server start --port 5007

# Run client tests (automatically captures screenshot of results)
python -m cli.main test client --port 5007

# Disable screenshot for faster runs
python -m cli.main test client --port 5007 --no-screenshot
```

The CLI returns structured test results (pass/fail counts, failing test names, error messages) directly in the terminal output, enabling fast edit-test-fix cycles without browser interaction.

## Running Client Tests via Claude Code Browser Control
Alternatively, Claude Code can run Brython tests using the Chrome browser extension:

1. **Prerequisites**: Install the Claude Chrome extension and ensure Chrome is open with the extension active.
2. **Workflow**: Claude Code can start the Flask app, navigate to `http://127.0.0.1:5000/`, and run tests programmatically.
3. **Duration**: The full client test suite (~4,200 tests) takes about 10 minutes on a 4-core machine.
4. **Usage**: Ask Claude Code to "run the client tests" or "run the brython tests".

### Programmatic Test API
The app exposes JavaScript functions for programmatic test execution:

```javascript
// Start tests (returns immediately, tests run async)
window.startMatHudTests()  // Returns: {"status":"started"}

// Poll for results (the whole suite takes about 10 minutes)
window.getMatHudTestResults()
// Returns while running: {"status":"running"}
// Returns when complete: {"tests_run":4185,"failures":0,"errors":0,"failing_tests":[],"error_tests":[]}
```

This allows Claude Code to get test results as structured JSON without parsing screenshots.

## Running Client Tests Headlessly (CI / Sandbox / Unattended)

Client tests CANNOT be run with pytest — they depend on the Brython runtime which only
exists inside a browser. Running `pytest` on files under `static/client/` will always fail
with `ImportError: cannot import name 'aio' from 'browser'`.

To run client tests headlessly (e.g. inside a Docker container or CI):

```bash
# 1. Start the Flask server in the background
python app.py &
sleep 5  # wait for server to be ready

# 2. Run client tests via the CLI (uses Selenium + headless Chromium)
python -m cli.main test client --start-server --timeout 1200 --json

# Or if server is already running on a specific port:
python -m cli.main test client --port 5000 --timeout 1200 --json
```

CI runs the same suite in the `client-tests` job and the scenario catalogue in `scenario-replay`; a failure in either fails the job.

The `--json` flag returns structured results. The `--start-server` flag auto-starts Flask. The CLI runs Python through `./venv`'s interpreter, or the interpreter running the CLI when `./venv` is missing (e.g. in a git worktree).

For a lightweight test environment without the text-to-speech stack (several GB), install `requirements-ci.txt` (the package list CI uses) instead of `requirements.txt`, either into `./venv` or into a separate venv whose interpreter runs the CLI. TTS then reports itself unavailable and its tests are skipped.

**Important**: When running "all tests", run server and client test suites separately:
```bash
# Server tests (pytest-based, pure Python)
python -m pytest server_tests/ -v

# Client tests (Selenium-based, runs in browser)
python -m cli.main test client --start-server --timeout 1200 --json
```

Never pass `static/client/` paths to pytest — it will fail on every Brython import.

## Common Issues & Solutions
1. If a test raises `ModuleNotFoundError: No module named 'browser'`, move it to the Brython runner.
   A module that only imports `browser` at the top can still run under pytest after `from server_tests import client_renderer`, which installs a browser stub; `Canvas` and `FunctionRegistry` load this way.
2. Remember everything under `static/client/` requires the browser runtime; CPython cannot import `browser`.
3. Use the Brython DOM helpers (`document`, `window`, `html`, `svg`) for any canvas interaction.

## When in doubt:
1. If a module imports `from browser import ...`, treat it as Brython-only.
2. If logic stays pure Python, exercise it with pytest.
3. If pytest reports "No module named 'browser'", rerun the test suite inside the browser harness.

---

# Adding New Features

This section covers two scenarios: adding a new drawable type (full checklist) and adding capabilities to an existing manager (simpler path).

## Commit Ordering for PRs

When implementing features, structure commits to isolate concerns:

1. **Core model/algorithm** - Standalone, testable implementation
2. **Manager integration** - CRUD operations with undo/redo archiving
3. **Rendering support** - Renderable class and renderer registration (if visual)
4. **Tool wiring** - FunctionRegistry, WorkspaceManager
5. **AI tool definitions** - JSON schema in `server/tool_definitions/`
6. **Tests** - Validation, manager, and rendering tests
7. **Documentation** - Example Prompts, update `documentation/Roadmap.md`

## Adding a New Drawable Type

Follow this checklist when introducing a new drawable type:

### 1. Define Core Constants
- Create styling defaults or limits in `static/client/constants.py`.
- Update `rendering/style_manager.py` if the renderer needs access to new constants.

### 2. Implement the Drawable Model
- Add the drawable class under `static/client/drawables/`.
- Inherit from `drawables.drawable.Drawable` and provide:
  - Comprehensive docstring describing the drawable's purpose.
  - Required attributes with validation.
  - `get_class_name`, serialization via `get_state`, and deep copy logic.
  - Optional helpers for transformations (`translate`, `rotate`).
- Keep the class free of rendering-specific code.

### 3. Extend Managers and Containers
- Update `DrawablesContainer` with a convenience property for the new class.
- Implement a dedicated manager in `static/client/managers/`.
- Create the manager in `DrawableManager.__init__`. Callers reach it directly (`canvas.drawable_manager.circle_manager.delete_circle(...)`); `DrawableManager` has no pass-through methods.
- Add undo/redo archiving in manager methods before mutating state, and end them with `redraw_if_enabled(self.canvas)` (`managers/redraw.py`).
- Write its restore function in `workspace/restore/` (it raises when the saved item cannot come back) and add its saved bucket to `RESTORE_STEPS` in `canvas_restorer.py`, after everything it is built on.
- A new plot kind is one `PLOT_KINDS` row in `static/client/managers/plot_kinds.py` (builder, materialize and delete method names on `StatisticsManager`), plus a formatter spec in `server/canvas_state_formatter.py` and `cli/scenarios/geometry.PLOT_TYPES` (`server_tests/test_drawable_wiring.py`, `test_plot_kinds.py` and `test_plot_table_guards.py` check them). A new distribution is one `DISTRIBUTIONS` entry plus its name in `DISTRIBUTION_TYPES` (`server/tool_definitions/distribution_schema.py`, the enum of both distribution tools); a new parameter joins `SHARED_PARAM_NAMES` and the shared `distribution_params` schema (`test_plot_table_guards.py` checks both against the table). A kind deriving drawables other than Bars also needs the save-time Bar drop and Canvas pruning changed.

### 4. Register the Tools
- Bind each tool to its manager method in `FunctionRegistry`, with parameters named as in the tool's schema (`server_tests/test_tool_signatures.py` checks it). A null argument means "not given", so the method must accept `None` where the schema allows null.
- `Canvas` gets no pass-through method. The ones it still has (`create_point`, `get_segment_by_name`, ...) are there because other app code uses them.

### 5. Update AI Function Definitions
- Add JSON schema entries for create/delete commands to the category's file in `server/tool_definitions/` (a new category also joins `server/functions_definitions.py`), and the tools to `server/tool_search/categories.py`.
- If server-side tools need client constants, mirror values through `server/mirror_client_modules.py`.

### 6. Implement Rendering Support
- Create a helper in `rendering/shared_drawable_renderers.py`.
- Add it to `_HELPERS` in `rendering/cached_render_plan.py` under the class name `get_class_name` returns, with a `ViewMode` saying when a plan must be rebuilt on zoom or pan (`FIXED` unless it samples the view). Both renderers draw every class listed there; a drawable drawn only through its parts goes on `DRAWN_BY_PARTS` in `server_tests/test_drawable_wiring.py` instead.

### 7. Add Tests
- Introduce unit tests in `static/client/client_tests/` covering:
  - Drawable validation and state serialization.
  - Manager operations (create/delete with undo archiving).
  - Rendering helper behavior via `SimpleMock` primitives.

### 8. Update Documentation
- Describe new capabilities in relevant documents.

## Adding Capabilities to Existing Managers

For features that extend existing managers (e.g., `fit_regression` in `StatisticsManager`), the path is simpler:

1. **Core algorithm** - Implement in a new module or within the manager
2. **Manager method** - Add method with undo/redo archiving if it mutates state
3. **Tool wiring** - Bind the tool to the manager method in `FunctionRegistry`
4. **AI tool definition** - JSON schema in `server/tool_definitions/`
5. **Tests** - Pure Python tests for algorithm, Brython tests for Canvas integration
6. **Documentation** - Example Prompts

**Note:** If the feature evaluates an expression in its own variables (e.g., θ for polar curves, k for sequences, x and y for implicit curves), call `compile_expression(text, variables=(...), functions=FUNCTIONS_ALL or FUNCTIONS_CURVE)` from `expressions/compiled_expression.py` and `bind()` it, instead of adding a parsing method to `expressions/expression_validator.py`.

## Adding a Function Expressions May Call

Add one row to `FUNCTIONS` in `static/client/expressions/expression_functions.py` (callable, or its name in `expressions/function_implementations.py` when it needs the browser, arity, math.js name, aliases, flags); the validator's whitelist, aliases and namespaces and the evaluator's routing derive from it. A row with `described=True` must also be named in the hand-written `evaluate_expression` description in `server/tool_definitions/evaluation.py`, and a curve-safe one-argument row needs sample points in `client_tests/test_expression_functions.py`; the tests fail until both are done.

---

# Sample Prompts

## Basic Drawing
- `create point at (10, 20) named A`
- `draw a segment from (0,0) to (3,4) called s1`
- `construct a circle with center A and radius 50`
- `create a triangle with vertices (0,0), (4,0), (2,3.464)`
- `plot the function y = x^2 from x = -5 to 5`

## Statistics
- `plot a continuous normal distribution with mean 0 and sigma 1, shade from -1 to 1`
- `plot a bar chart with values [10, 20, 5] and labels ["A", "B", "C"]`
- `compute descriptive statistics for [10, 20, 30, 40, 50]`

## Parametric and Polar Curves
- `draw a parametric circle with x(t) = cos(t) and y(t) = sin(t)`
- `plot the cardioid r = 1 + cos(θ)` (polar curves take θ or theta; `r = θ` from 0 to 6*pi is a spiral)
- `plot a spiral using x(t) = t*cos(t) and y(t) = t*sin(t) with t from 0 to 6*pi`
- `create a Lissajous curve with x(t) = sin(3*t) and y(t) = sin(2*t)`

## Graph Theory
- `create an undirected weighted graph named G1 with vertices A,B,C,D and edges A-B (1), B-C (2), A-C (4), C-D (1)`
- `on graph G1, find the shortest path from A to D and highlight the edges`
- `create a DAG named D1 with vertices A,B,C,D and edges A->B, A->C, B->D, C->D; topologically sort it`

## Calculus & Algebra
- `evaluate expression 3*A.x + 10`
- `what is the derivative of x^3 + 2x - 1 with respect to x?`
- `calculate the integral of 2x from x=0 to x=3`
- `solve the equation x^2 - 5x + 6 = 0 for x`

## Linear Algebra
- `evaluate linear algebra expression with A=[[1,2],[3,4]] and B=[[5,6],[7,8]]: inv(A) * B`

## Canvas Control
- `zoom in on the canvas`
- `fit the view to show math bounds left -20, right 30, top 15, bottom -10`
- `undo the last action`
- `clear the entire canvas`

## Workspace
- `save the current workspace as 'MyProject'`
- `load workspace 'MyProject'`
- `list all saved workspaces`

---

# Git Commit Guidelines

- ALWAYS review/reread all diffs (`git diff`) before staging or committing changes
- Do NOT add `Co-Authored-By` lines to commit messages (this is an open source MIT project)
- Keep commit messages clean and focused on describing the changes
- Use imperative mood (e.g., "Add feature" not "Added feature")

---

# Worktree Configuration

- IDE configs (`.vscode/`, `.cursor/`) are in `.git/info/exclude` (local ignore, not in public `.gitignore`)
- `.worktreeinclude` lists gitignored files to auto-copy to new worktrees (`.env`, IDE configs)
- When creating worktrees, Claude Code reads `.worktreeinclude` and copies matching gitignored files automatically
