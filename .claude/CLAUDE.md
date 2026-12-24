# MatHud Project Overview

## Purpose
MatHud pairs a canvas with an AI assistant so users can sketch geometric scenes, analyze mathematically, and iterate quickly inside a single workspace.

## Vision
The long-term goal is a mathematical heads-up display: an AI that looks at a real situation, models it mathematically and explains it by voice and with drawings over what the user sees, on smart glasses or in VR, in 3D as well as 2D. This repository is the prototype and foundation (desktop and web now; Android is the next platform, then glasses and VR; 3D comes to this app first) and may be rewritten in another stack, so keep the parts that must carry over clean and stack-independent. Scope is practical math grown from the scientific graphing calculator tradition plus what real-world problems need, not every advanced field (see the scope rule in the Roadmap's Direction). Parts to keep stack-independent: the AI-first operating model, the tool contract, math-only drawable models, the scene state shared by user and model, checked math, the saved-state schema and the scenario catalogue (see `documentation/Project Architecture.txt`, "Vision and the Role of This Codebase", and `documentation/Roadmap.md`, "The path to the HUD").

## AI-First Product Direction
1. Users tell the AI what they want; the AI runs tool workflows. The canvas is the output and inspection surface, not the primary control channel.
2. Direct gestures are optional accelerators and never required for a core task. In regular use the app never pans or zooms the canvas on its own.
3. New features should improve intent resolution, deterministic execution (atomic actions, reliable undo and redo) and explainable AI actions: what was resolved, what changed and why.

## Architecture at a Glance
1. Frontend: HTML plus Brython (`static/client/`) render the canvas, manage UI flows, and execute client tests inside the browser.
2. Backend: Flask (`app.py`, `server/`) exposes HTTP routes, workspace persistence, and AI provider calls (OpenAI, Anthropic, OpenRouter, local).
3. AI and vision: `server/functions_definitions.py` lists the callable tools (defined in `server/tool_definitions/`); with vision on, the browser captures the canvas (`static/client/chat/canvas_snapshot.py`) and sends it with the prompt as `canvas_snapshot`.
   Providers live in `server/providers/`; `server/providers/local/` holds LocalAgent, which serves whatever model a local llama-server reports from `/v1/models`.
4. Math tooling: SymPy on the server provides symbolic algebra (`server/sympy_cas.py`), math.js handles numeric evaluation and checks, and MathJax renders LaTeX.

## Where to Read More
1. `documentation/Project Architecture.txt`: where things are and how they work (chat turn, canvas, rendering, symbolic math, plots).
2. `documentation/Roadmap.md`: direction, scope rule and open work. `documentation/Known Gaps.md`: small known limits of finished features.
3. `documentation/Example Prompts.txt`: prompts for every capability. `server/tool_definitions/` defines every tool the model can call.
4. `documentation/development/`: adding a drawable, scenario tests, the canvas prompt format, the desktop window. `cli/README.md`: command line tools.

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
MATHUD_ALLOWED_HOSTS=        # Further host names a local app answers to (default: 127.0.0.1, localhost, [::1])
MATHUD_DEBUG=                # 1: Flask debug mode (off by default)
MATHUD_TOOL_EXPOSURE=search  # search: search_tools + essentials up front (default) | full: every tool
MATHUD_CANVAS_FORMAT=text    # Canvas in prompts: text (default) | min_json | json (legacy prompt JSON)
MATHUD_CANVAS_BUDGET_TOKENS= # Canvas block cap; default 4000 (cloud) / 1500 (local), 0 = unlimited
```

## Running the App
1. Launch: `python app.py`
2. Open `http://127.0.0.1:5000/` in a browser (Chrome, Firefox, or Edge).
3. Stop with `Ctrl+C`.

### Desktop Window
`python mathud_desktop.py` serves the app and opens it in a native window (needs `requirements-desktop.txt`); `--automation-port N` lets the CLI drive it. See `documentation/development/desktop_window.md`. When testing it yourself:
1. Start your own window on free ports (e.g. `--port 5110 --automation-port 9301`) with `LOCALAPPDATA` pointed at a scratch directory; never attach to a window you did not start.
2. The window loads `.env`. For a run that must not reach a paid provider, set `OPENAI_API_KEY=`, `ANTHROPIC_API_KEY=`, `OPENROUTER_API_KEY=` (empty values win over `.env`), `TOOL_SEARCH_MODE=local` and `MATHUD_WORKSPACES_DIR` to a scratch directory in its environment.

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

# Project Structure

`documentation/Project Architecture.txt` maps every folder. The parts that are easy to get wrong:

1. **Server** (`server/`): routes are registered by `register_routes`, one module per topic in `routes/`, not through blueprints. `request_protection.py` guards every route: a local app answers only to local host names, and never to requests from another site. `openai_api_base.py` runs every model request; a provider only implements `_read_stream`, which feeds a `StreamedReply` and returns a `ReplyOutcome`, and `_request_whole_reply` / `_store_choice` for replies that are not streamed. The order of the rules in `tool_search/intents/rules.py` is behaviour.
2. **Tools**: a tool is its schema in `server/tool_definitions/`, its place in `server/tool_search/categories.py` and `static/client/tools/tool_kinds.py`, and its binding in `static/client/tools/function_registry.py`, straight to the manager method or pure function that does it, with the same parameter names. `DrawableManager` and `Canvas` get no pass-through methods.
3. **Drawables** hold math coordinates only; managers create, change and delete them, archive for undo first and end with `redraw_if_enabled(self.canvas)`; renderers draw them.
4. **Expressions**: `expressions/expression_functions.py` is the one table of functions, and `compile_expression(text, variables, functions)` in `expressions/compiled_expression.py` the way to evaluate one in its own variables. `log(x)` is base 10 and `ln(x)` natural in Python, math.js (`static/mathjs_notation.js`) and SymPy alike.
   Every text math.js reads goes through `static/mathjs_guard.js`, which refuses property access, assignments, objects and functions that run text. Never call math.js's own parser around it.
5. **Symbolic math**: SymPy in a worker process (`server/sympy_cas.py`) is the only symbolic engine, and the client checks each result numerically (`static/client/utils/cas/`). Numbers in its responses are text.
6. **Saved state**: each bucket has a restore function in `static/client/workspace/restore/`; `RESTORE_STEPS` gives the order. Old workspaces must keep loading. A new drawable's saved expressions join `EXPRESSION_ARGS` in `workspace/saved_notation.py`.
7. `tools/json_safe.py` turns tool results into plain JSON: a failed Brython `json.dumps` breaks later dumps of the same objects ("Circular reference detected").
8. Logs, sessions and workspaces are written to the project folder.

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
- When Brython-only modules require stubs, place them in `static/client/type_stubs/`, which `mypy_path` names.

## Code Quality
- Run linting at the end of every editing cycle before committing.
- Run plain `python -m mypy`: it checks the files listed in `mypy.ini` (`files =`), client files included, as CI does. Add new files to that list.
- Format only the files you touched, and only those already formatted; `ruff format` on a whole folder rewrites unrelated ones.

---

# Brython Environment Context

## What is Brython?
**Brython** (Python in the browser) - Python runs in the browser, NOT server-side Python. This is critical for understanding the development environment and testing approach.

## Key Brython Concepts
1. `from browser import document, window, html, svg` pulls Brython DOM helpers.
2. Client-side Python lives in `static/client/` and executes in the browser.
3. Brython-only modules are unavailable to plain CPython tests.
4. A bare annotation (no value) whose type runs over several lines breaks Brython: the module fails with "Invalid string length" and the app does not load. Name the type with an alias instead. Brython also keeps bound methods on the instance: a method assigned over one that was already read is never called. A `nonlocal` name used in a block nested in another block (an `if` inside a `try`) stops Brython 3.15 with "Cannot read properties of undefined (reading 'Symbol(ID)')": keep such state in a dict or an object. In 3.15, `x // 0.0` gives 0.0 instead of raising, a `with` block (so also `assertRaises`) gets a JavaScript error unconverted, and a `for` loop refuses MathJax's own list type (copy it with `Array.from`).
5. Brython transpiles Python to JavaScript at runtime. It is served from `static/vendor/` (with math.js, MathJax and the Inter font), not from a CDN, so the app works offline; versions and SHA-256 hashes are pinned in `scripts/vendor_js_libs.py` (`--check` verifies the files, `server_tests/test_vendored_libs.py` enforces no external URLs in `templates/`).

---

# Rendering

`rendering/factory.create_renderer` tries `canvas2d`, then `svg`. The SVG renderer is a frozen fallback: keep it working, add nothing to it. The `#math-svg` element receives the pointer events for both. Details and diagnostic flags: "Rendering Architecture" in the architecture file.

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

---

# Adding New Features

## Commit Ordering for PRs

When implementing features, structure commits to isolate concerns:

1. **Core model/algorithm** - Standalone, testable implementation
2. **Manager integration** - CRUD operations with undo/redo archiving
3. **Rendering support** - Renderable class and renderer registration (if visual)
4. **Tool wiring** - FunctionRegistry, WorkspaceManager
5. **AI tool definitions** - JSON schema in `server/tool_definitions/`
6. **Tests** - Validation, manager, and rendering tests
7. **Documentation** - Example Prompts, `documentation/Roadmap.md` (open work), `documentation/Known Gaps.md` (small known limits)

## Adding a New Drawable Type

Follow `documentation/development/adding_new_drawable.md` (constants, model, manager, restore step, tools, rendering, tests). `server_tests/test_drawable_wiring.py`, `test_plot_kinds.py` and `test_plot_table_guards.py` catch most missing steps, but not an unregistered client test class.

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

# Git Commit Guidelines

- ALWAYS review/reread all diffs (`git diff`) before staging or committing changes
- Do NOT add `Co-Authored-By` lines, signature lines or AI attribution to commits, PRs or code comments (this is an open source MIT project)
- Keep commit messages clean and focused on describing the changes
- Use imperative mood (e.g., "Add feature" not "Added feature")

---

# Worktree Configuration

- IDE configs (`.vscode/`, `.cursor/`) are in `.git/info/exclude` (local ignore, not in public `.gitignore`)
- `.worktreeinclude` lists gitignored files to auto-copy to new worktrees (`.env`, IDE configs)
- When creating worktrees, Claude Code reads `.worktreeinclude` and copies matching gitignored files automatically
