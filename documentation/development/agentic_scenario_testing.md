# Agentic Scenario Testing

The scenarios in `scenarios/*.json` test the app the way a model uses it: a request that needs several chained tool calls, run by the real client in a browser, with checks on the resulting canvas. In `replay` mode each scenario's own reference calls run and no model is involved; CI does this on every push and pull request (`scenario-replay` in `.github/workflows/tests.yml`), and a failure fails the job. In `live` mode a model gets the prompts; those runs are made by hand, because CI has no keys and no GPU.

Failures are classified as app bug, model mistake, non-deterministic, infrastructure or known bug. Not covered: pixel-level rendering, and free-form prose beyond numbers and names in an answer.

The original design (goals, rejected alternatives, the catalogue in prose, the evidence for each bug found, the phases it was built in) is in this file's history, last at commit `a896cf5`. K numbers below are bugs; `scenarios/known_bugs.json` names them.

## How to run

```
python -m cli.main test scenarios --mode replay --start-server            # the whole catalogue, about 50 s
python -m cli.main test scenarios --mode replay --smoke --start-server    # the 12 smoke scenarios, about 25 s
python -m cli.main test scenarios --ids GEO-04,CV --tags undo --port 5000 # a running server; filters combine
python -m cli.main test scenarios --dry-run                               # validate every file and print the plan
python -m cli.main test scenarios --regrade logs/scenario_runs/<time>/results.json
python -m cli.main test scenarios --mode live --smoke                     # the local model on llama-server
python -m cli.main test scenarios --mode live --models ID --repeats 3 --ids GEO,CON
python -m cli.main test scenarios --mode live --provider openrouter --models deepseek/deepseek-v4.1-flash --smoke --dry-run
python -m cli.main test scenarios --mode retrace logs/scenario_runs/<time>/results.json
python -m cli.main test scenarios --mode live --attach-desktop 9333 --ids GEO-01   # in the open desktop window
```

1. `--start-server` starts `app.py` on `--port` (or the next free port) with `MATHUD_WORKSPACES_DIR` pointing at a temporary directory, and stops it afterwards. With `--port` alone the server must already run; scenarios that save or load workspaces are then skipped unless `--allow-workspace-writes` is given, because they would use that server's workspace directory.
2. `--ids` (alias `--only`) takes scenario ids or areas (`GEO-04`, `CV`), `--tags` takes tags; both repeat or take commas.
3. Output goes to `--out` (default `logs/scenario_runs/<time>/`): `results.jsonl` (started fresh by each run, one record per step as it finishes; every record carries its `attempt`, and a retried scenario's abandoned attempt is followed by an `attempt_discarded` record), then `results.json` (final attempts only) and `summary.md` (also on Ctrl+C), and `failures/<scenario>__<step>.json` and `.png` for every step with an unexpected failure (`--known-artifacts` adds them for expected failures). Artifact paths are stored relative to the output directory. `--json` prints the summary as JSON. `--regrade` honours `--ids`, `--tags` and `--smoke`.
4. Check statuses: `pass`, `fail`, `error` (a check that could not be evaluated; also when it is marked `known`, since a crash is not the bug's failure), `xfail` (a failing check marked `known`, or an invariant failure excused by a waiver), `xpass` (a `known` check that passed: "fixed? K<n>"), `warn` (I1's cross-bucket name clash), `skip` (answer checks in replay) and `unrecorded` (the check needs a function sample the run did not store, which can happen in `--regrade` after a check was edited; rerun the replay). Scenario statuses: `fail` (any `fail` or `error`), else `xpass`, else `xfail` (a check marked `known` failed), else `waived` (only waived invariants failed), else `pass`. A waiver that excused nothing in the run is listed as "waiver I5:K1 (global) unused" (or with the scenario id for a scenario waiver), an xpass-style hint that the bug may be fixed.
5. Exit codes: 0 with no unexpected failures, 1 with any `fail` or `error` (including a scenario the browser could not finish), 2 for invalid scenario files or a missing server, 130 when interrupted. Expected failures, waived failures, xpasses, unused waivers and unrecorded checks never fail the run.
6. Adding a scenario: add it to its area file, run it with `--ids`, and give every check that fails because of an app bug `"known": "K<n>"`, and add the bug to `scenarios/known_bugs.json`. `server_tests/test_cli/test_scenario_catalogue.py` loads and validates every file in the server suite.
7. Live mode (`--mode live`) always starts its own server, with the settings of [Run modes](#run-modes) pinned and recorded in the run config (`server_env`): `--tool-exposure` (default `search`), `--canvas-format` (`text`), `--canvas-budget` (the provider default), `--tool-search-mode` (`hybrid` for local, `local` for OpenRouter), `--local-reasoning-effort` (`medium`), `MATHUD_WORKSPACES_DIR` (a temporary directory), `REQUIRE_AUTH=false`, `MATHUD_OPENROUTER_MAX_RETRIES=0`, and every provider key the run does not use set to an empty string, which python-dotenv never overrides. Before the first message the harness reads `/api/available_models` and aborts (exit 2) unless every model is registered under the provider (`local_agent`; `openrouter_paid` or `openrouter_free`). Without `--models` a local run uses every model llama-server serves; OpenRouter needs `--models`.
   - Each scenario starts with a reset session and a `POST /new_conversation`; setup and `do` steps run as replay. A turn sends the prompt with `sendMatHudMessage`, polls `getMatHudTurnStatus` every 0.2 s and stops the turn with `stopMatHudTurn` after `timeout_s` (default `--turn-timeout` 300). The turn's request cap `max_requests` (default `--turn-max-requests` 8) goes to the client with the message (`sendMatHudMessage` option `max_requests`), which ends the turn with outcome `max_requests` instead of sending a request beyond it, so a turn sends at most `max_requests` requests; the harness stops a turn still running past the cap only as a backstop. The message also raises the client's own response timeouts (60 s for a first reply, 300 s after tool results) to `timeout_s` + 30 s (option `response_timeout_ms`), so a local model may think longer than 60 s. A scenario's `limits` override both, and `limits.max_tool_calls` becomes a `max_tool_calls` check graded only live. The turn record holds the prompt, every executed batch from the action traces (calls with arguments and results, plus the trace's `state_delta`), the assistant texts (`final_text` is the last non-empty one), the turn metrics, the turn outcome (`stop`, `error` with its `error_source`, `truncated`, `filtered`, `max_requests`, `abandoned`, or the harness's `timeout`, `request_cap`, `not_started`) and the signals of [Classifying failures](#classifying-failures) (calls against the reference, tool errors and the ones recovered from, dropped calls). Live runs are serial and never retry a scenario. After a stopped, timed-out or failed turn (whose last request is counted as sent), and before every scenario, the harness waits (up to 120 s, `drain_s` in the turn record) until `GET /api/requests_in_flight` reports no model request running: the server drops a stopped turn's late reply (see the generation in `server/conversation/conversation.py`), and the wait keeps that request from sharing the model server with the next turn.
   - `--provider openrouter` adds the spend guards: the plan (turns times each turn's request cap, times models and `--repeats`) must fit `--max-requests` (default 250) before anything is sent; each turn's client limit is also capped at the requests the run has left, so the run's total is hard too, and the turn that uses up the cap ends the run (exit 1); a request in flight counts as sent, also when a turn breaks off on a browser or hook error. `--dry-run` prints the plan and, for OpenRouter, a cost ceiling from `server/model_prices.py`.
   - A failing scenario, and every scenario with a turn of more than one batch of counted calls, is retraced at once (unless `--no-retrace`): its executed calls run again batch by batch on a fresh session, each turn's batches in one undo group as the chat turn ran them (`runMatHudToolCalls` option `turn`), and the canvases and undo depths are compared after every step, which classifies its failures. When the retrace reproduces the live canvas, its I4 (batch by batch) and I5 (per turn, following any undo or redo calls) verdicts replace the live turn-level ones (`judged_by: retrace`). A scenario with a turn that ended in `timeout`, `request_cap` or `not_started`, in an `error` from the provider or the transport, or whose action traces could not be read, is `infra` from that turn on, is not retraced and is left out of the pass rates. An `error` raised by the app itself (`error_source` `client`: an exception in the browser while handling the reply; `server`: an exception in the route) is `app`, and so is a turn the server `abandoned`: the harness's tab is the only client of its server and stops turns only through the client, so an abandoned turn points at the app's turn bookkeeping. The live command exits 1 on `app` or `nondeterministic` failures, on a stop at the request cap, and when more than `--max-infra-rate` (default 0.5) of the runs, or all of them, are `infra`; model mistakes are measurements. `summary.md` adds a per-model table (pass rates, failure classes, mean turn time, first token, requests and tokens, calls against the reference, tool errors, dropped calls) and, with `--repeats` or several models, passes per scenario.
8. `--mode retrace RESULTS` retraces every run stored in a live `results.json` on a server of its own and writes its results to `retrace-<time>/` next to it, with a table of the live runs, their classes and whether each was reproduced; runs with an infrastructure failure are left out, and `--dry-run` lists what would be retraced. `--regrade` also works on live results (answer checks use the stored final text), and regrades the stored retrace steps too.
9. `--attach-desktop N` runs `--mode replay` or `--mode live` in the desktop window opened with `python mathud_desktop.py --automation-port N`, with `--pace` seconds after each step (default 1.5). It asks before resetting the window unless `--yes`, pins nothing (the app's `.env` applies; see [Attach mode](#attach-mode)) and keeps the model guard.

## How a scenario runs

```
 harness (CPython)                          browser (Brython app)                  Flask + provider
 ─────────────────                          ─────────────────────                  ────────────────
 load scenarios/*.json, validate
 start server (pinned env) ───────────────────────────────────────────────────────▶ app.py --port N
 open headless Chrome, wait for app ──────▶ page loads (≈3 s)
 per scenario:
   resetMatHudSession(fixture?) ──────────▶ clear canvas, undo stacks, names,
                                            traces, metrics, chat; POST
                                            /new_conversation ─────────────────────▶ reset history
   setup batches: runMatHudToolCalls ─────▶ same path as a model batch
   per step:
     replay: runMatHudToolCalls(reference)
     live:   sendMatHudMessage(prompt) ───▶ ai_interface.send_user_message ──────▶ model ⇄ search_tools
             poll getMatHudTurnStatus ◀──── tool batches run in the client ◀──────── tool calls
             (stop after the timeout or the cap)
     scripted: runMatHudToolCalls(do)       (undo, save/load, ...)
     read getMatHudCanvasState({inspect})
          getActionTraces(), getMatHudLastTurnMetrics()
     run checks (pure Python) and invariants
     on failure: screenshot + state saved
   append one record per step to results.jsonl
 write results.json and summary.md (also on Ctrl+C)
```

Each scenario starts from a reset session rather than a page reload. A reload is still used after a failed or timed-out step, in case the page is in a bad state. One prototype run hung once after about 60 reloads, and a rerun passed in 6 s, so every step needs a timeout and the harness must be able to restart the browser.

## Client hooks

These follow the existing pattern: functions on `window` that take and return JSON strings, like `getMatHudTestResults`. They live in one new Brython module, `static/client/testing/scenario_hooks.py`, registered from `main.py` next to `startMatHudTests`. Its logic sits in pure-Python helpers so the Brython runner can test it.

| Hook | Returns | Notes |
|---|---|---|
| `getMatHudCanvasState(optionsJson)` | `{"state": <get_canvas_state()>, "inspection": {...}?}` | `{"inspect": true}` adds, per drawable: class, name, `color`, the attached label (text, visible), derived values (angle `angle_degrees` and its vertex and arms, polygon vertices in order) and, for functions with listed vertical asymptotes, `asymptote_probes` (`[a, f(a - h), f(a + h)]`). It also adds `undo_depth`, `redo_depth`, `coordinate_mode`, `grid_visible` (cartesian, polar, active), `polar_radial_spacing` and the name-generator hints. These are the things `get_canvas_state` does not show (K5, K17, K25). `samples` (`{name or "*": [x, ...]}`) and `t_samples` add function values computed by the app's own evaluator. |
| `runMatHudToolCalls(callsJson, optionsJson?)` | `{"traced": [...], "undoable": [...], "state": ..., "trace_id", "undo_depth_before", "undo_depth_after", "redo_depth_before", "redo_depth_after"}` | Runs one batch through `AIInterface.execute_tool_batch`, the method both model response paths now use: `ProcessFunctionCalls.get_results_traced(calls, ai.available_functions, ai.undoable_functions, canvas)`, result storage, the current turn's metrics and an action trace, so replay and live leave identical traces. Calls are `{"function_name", "arguments"}` or the scenario form `{"tool", "args"}`. The batch is one undo step, as a reply of one batch is; option `turn` (`"continue"`, then `"end"` for the last batch) runs a reply of several batches in one undo group, as a chat turn does. A call without it first closes a group left open. The prototype used `__BRYTHON__.runPythonSource` to do this; the hook replaces that trick. |
| `sendMatHudMessage(text, modelId)` | `{"status": "started"}`, `"busy"` or `{"status": "error", ...}` | Sets `#ai-model-selector` to `modelId` and fails if that option is missing. Turns vision off unless asked. Then calls `ai_interface.send_user_message(text)`. |
| `getMatHudTurnStatus()` | `{"processing": bool, "completed_turns": n, "last_outcome": ..., "tool_batches": k, "requests": r, "tool_calls": c}` | "Done" means `processing` is false and `completed_turns` went up. `requests` and `tool_batches` let the harness enforce per-turn caps while a turn runs. The client itself has no tool-loop cap. |
| `stopMatHudTurn()` | `{"status": ...}` | `ai_interface.stop_ai_processing()`. Used for caps and timeouts. The client's own timeout is 60 s for the first response and 300 s after tool results (`constants.py`). |
| `fitMatHudView(optionsJson?)` | `{"status": "ok", "fitted": bool, "extent", "view"}` or `"busy"` | Zooms the view (through `Canvas.zoom`, like a mouse zoom: no undo entry, redo stack and drawables untouched, coordinate mode kept) to the bounding box of every drawable plus 12% padding on each side: points, segment, vector and polygon vertices, circles, arcs and rotated ellipses by their extent, labels, bars, parametric curves by samples, functions over their bounds with Tukey-fenced samples so an asymptote does not stretch the view. An empty canvas leaves the view alone; a single point gets a window of about +-1. Added for attach mode. Only the automation paths call it (the hook, attach mode, `desktop prompt` and `desktop fit`): in regular use the app never pans or zooms the canvas on its own. |
| `matHudExplanation(commandJson?)` | `{"status": "ok", "open": bool, "on": bool, "step": index or null, "steps": n, "closed_because"}` | Drives explanation mode: `{"open": {"title", "steps"}}` with steps as `show_explanation` takes them, though nothing is refused, `{"go_to": index}`, `{"switch": "off" or "on"}`, `{"close": true}`; without a command it only says how the mode stands. |
| `resetMatHudSession(optionsJson?)` | `{"status": ...}` | Closes an open explanation. Clears the drawables without archiving. Clears the undo and redo stacks, computations, the name-generator state, view, coordinate system (cartesian), grid visibility, both grids' zoom-adapted spacing (through `Canvas.reset`, which resets the polar grid's too since the K25 fix), traces and metrics. Options: `fixture` restores a canvas state through `WorkspaceManager`'s restore phases and then clears the undo stack; `chat` (default true) clears the chat DOM; `conversation` (default false) POSTs `/new_conversation`. Replay leaves it off because every POST starts a new server session log and `log_manager.py` keeps only the newest 50. It never saves a workspace. |

`runMatHudToolCalls` answers `{"status": "busy"}` while a chat turn runs, so scripted calls never mix into a user turn's canvas or metrics. `sendMatHudMessage` switches vision off only for the request it sends and restores the user's toggle afterwards. Tracing is diagnostic: if building or storing the action trace fails, `execute_tool_batch` logs a warning and returns `trace: None`, and the turn goes on (tool log, stop handling, the next request) without a trace summary.

The existing `getActionTraces()` / `clearActionTraces()` and `getMatHudLastTurnMetrics()` are used as they are; `state_delta` now reads real states (K20 fixed). The CLI's canvas commands use the hooks (K22 fixed): `canvas state` reads `getMatHudCanvasState` (`--inspect` adds the inspection view), and `canvas exec`, `clear`, `reset`, `undo`, `redo` and `zoom` run tools through `runMatHudToolCalls`.

One small server change was also needed, and is done: a `MATHUD_WORKSPACES_DIR` override (`server/config.py`, `get_workspaces_dir`). Workspace tools write into `./workspaces` of the checkout (`server/workspace_manager.py:59-66`), so without the override a scenario run would share that directory with the user's own workspaces. The harness points it at a temporary directory.

## Scenario files

Scenarios are plain JSON under `scenarios/`, one file per area (`scenarios/geometry.json`, `scenarios/constructions.json`, ...). JSON is enough: `tool_discovery_cases.yaml` already shows the repo avoids a PyYAML dependency. Example (GEO-04 from the catalogue):

```json
{
  "schema": 1,
  "scenarios": [
    {
      "id": "GEO-04",
      "title": "Point on a segment splits it; undo is one step",
      "tags": ["points", "segments", "undo"],
      "smoke": false,
      "known": [],
      "setup": {
        "fixture": null,
        "calls": [
          {"tool": "create_segment", "args": {"x1": 0, "y1": 0, "x2": 4, "y2": 0}},
          {"tool": "create_segment", "args": {"x1": 4, "y1": 0, "x2": 0, "y2": 3}},
          {"tool": "create_segment", "args": {"x1": 0, "y1": 3, "x2": 0, "y2": 0}}
        ]
      },
      "steps": [
        {"snapshot": "before"},
        {
          "user": "Mark a point M on segment AB at (2, 0).",
          "reference": [{"tool": "create_point", "args": {"x": 2, "y": 0, "name": "M"}}],
          "limits": {"max_tool_calls": 3, "timeout_s": 300},
          "checks": [
            {"bind": "M", "select": {"type": "Point", "at": [2, 0]}},
            {"check": "exists", "select": {"type": "Segment", "ends": [[0, 0], [4, 0]]}},
            {"check": "relation", "relation": "collinear",
             "select": [{"type": "Segment", "ends": [[2, 0], [0, 0]]}, {"type": "Segment", "ends": [[2, 0], [4, 0]]}]}
          ]
        },
        {"do": [{"tool": "undo", "args": {}}]},
        {"checks": [{"check": "state_equals", "snapshot": "before"}]}
      ]
    }
  ]
}
```

Rules:

1. `args` holds only the arguments that matter. The loader fills every other required argument with `null`, as a strict-schema model sends it, and then validates the call with `ToolArgumentValidator`. A pytest gate fails if any reference call has an unknown tool, an unknown argument or an invalid value. Filling in nulls matters: `create_colored_area` fails on `color: null` (K10), and only a reference that sends what a real model sends finds that.
2. Step kinds:
   - `user`: a chat turn. In live mode `user` is sent to the model; in replay mode `reference` runs instead.
   - `do`: scripted calls, run the same way in both modes and never shown to the model. Used for undo, save, clear and load, and for anything else that checks the app rather than the model.
   - `snapshot`: stores the current state and inspection view under a name.
   - `checks`: checks with no action attached.
3. `setup.fixture` names a canvas-state file, such as one from `server_tests/fixtures/canvas_states/`. `setup.calls` are replayed tool calls. Setup always runs as replay, even in live mode.
4. `limits` per turn: `max_tool_calls` (a model-quality check), `timeout_s` and `max_requests` (a hard stop through `stopMatHudTurn`).
5. `known` on a check (`"K<n>"`) makes it an expected failure. When it passes, the report shows XPASS ("fixed? K<n>"), so a fixed bug gets its marker removed. `known` on the scenario (a string or a list) lists every bug the scenario touches; the loader requires it to include every check-level mark and waiver. `invariants` (`{"I4": "K3"}`) waives an invariant for that scenario only; global waivers live in `scenarios/known_bugs.json`.
6. Every scenario gets two snapshots for free: `start` (after the reset and any fixture) and `setup` (after the setup calls). Steps are named `t1`, `t2` (turns), `do1` (scripted), `chk1` (checks only) and `snap1`, unless they set `id`.
7. Files also carry `"schema": 1` and `"area"`; a scenario may set `tol` (a number or `{"abs", "rel"}`), `targets` (what it aims at) and `allow_large` (switches off I7's magnitude limit).
8. A `reference` may be a list of call lists instead of a list of calls: a reply of several tool batches, which replay runs as a chat turn runs it, in one undo group (`runMatHudToolCalls` option `turn`), recording each batch's calls, undo depths and canvas. Mixing calls and lists is refused.
9. A check selects an object by name only when the prompt gives that name. Names a reference gives to objects it creates (a function `p`, lines `l1` and `l2`) are its own choice, and a model may choose others: select those objects by `only`, by `samples` (functions), by geometry, or bind them once and use the binding. `test_scenario_catalogue.py` refuses a check that selects such a name, by `name` or in a `where: {"args.*": ...}` clause, unless a prompt at or before that step gives it.

### Conventions

1. **Reference calls** show only the arguments that matter, with values written as JSON (`true`, `false`, `null`). Every other required argument is `null`, filled in by the loader. Tool and argument names are checked against `server/functions_definitions.py`.
2. **Names in references** are the ones the app assigns on a fresh canvas, for example the first circle centre is `A`, so its circle is `A(3)`. In live mode the model finds names from the canvas; checks select by geometry.
3. **Setup (scripted)** runs as replay in both modes. **Scripted steps** are harness actions that are never shown to the model.
4. **Invariants I1 to I7** run after every step of every scenario and are not repeated in the checks.
5. **Known bugs** are named in `scenarios/known_bugs.json`; a check marked with an open one is an expected failure until the bug is fixed.

## The check language

Checks are pure functions of stored data: the state and inspection view after each step, that step's tool calls and results, turn metrics and the final assistant text. That keeps them testable with pytest and makes `--regrade` possible without a browser.

**Geometry view.** The checker first builds a normalized view of a state:

- points resolved to coordinates;
- every segment, vector, polygon, circle, ellipse, arc and angle resolved to coordinates through its point references;
- functions as numeric samples, either taken in the browser through the inspection hook or computed by an evaluator in CPython.

**Selectors** pick objects without relying on names the model chose:

| Selector | Matches |
|---|---|
| `{"type": "Point", "name": "A"}` | By name, only when the user named the object in the prompt |
| `{"type": "Point", "at": [x, y]}` | A point within tolerance |
| `{"type": "Segment", "ends": [[x1, y1], [x2, y2]]}` | A segment with those endpoints, in either order |
| `{"type": "Triangle", "vertices": [[...], [...], [...]]}` | A polygon with that vertex set, in any rotation or orientation |
| `{"type": "Circle", "center": [x, y], "radius": r}` | Either field may be left out |
| `{"type": "Function", "samples": [[x, y], ...]}` | A function whose values match at those x |
| `{"type": "Circle", "only": true}` | The only object of that type; fails if there are zero or several |
| `{"type": "Point", "new_since": "before"}` | Objects added since a snapshot |
| `"$M"` | An object bound earlier with `{"bind": "M", "select": ...}`. Bindings follow the object by its bucket and name across steps. |
| `{"type": "Segment", "contains": [x, y]}`, `"through"`, `"slope"` | A segment containing a point, whose line passes through a point, or with that slope |
| `{"type": "Vector", "origin": [x, y], "tip": [x, y]}` | Vectors by either end (`ends` is ordered for vectors) |
| `{"type": "Point", "within": [xmin, ymin, xmax, ymax]}` | Objects whose position lies in a box |
| `{"type": "Label", "where": {"args.text": "hello", "inspect.color": "red"}}` | Any state or inspection field, by dotted path |
| `{"coords": [x, y]}` | A literal location, for relations |

`type` is the bucket name without its final `s` (`Point`, `Segment`, `CircleArc`, `FunctionsBoundedColoredArea`, ...), or a family: `Polygon`, `AnyFunction`, `ColoredArea`, `Graph`, `Plot`. Every selector may set its own `tol`.

**Outcome checks.** A failure in live mode is charged to the model, unless the replay fails too:

| Check | Meaning |
|---|---|
| `exists` / `absent` / `count` | Object selection with `==`, `<=` or `>=` |
| `point_at` / `moved` | Position, or displacement relative to a snapshot (`{"by": [dx, dy]}`) |
| `relation` | `point_on_circle`, `point_on_segment`, `point_on_line`, `point_on_function`, `collinear`, `parallel`, `perpendicular`, `midpoint_of`, `equal_length`, `equal_angles`, `tangent_to` (line to circle or function), `distance`, `length`, `slope`, `direction`, `angle_deg`, `area`, `function_value`, `inside` |
| `attribute` | A state or inspection field (`path`, e.g. `args.label.visible` or `inspect.color`) of a selected object, or of `"target": "view"`, `"state"` or `"inspection"`. Comparisons: `eq` (with `mod`), `ne`, `lt`, `le`, `gt`, `ge`, `contains`, `not_contains`, `set_eq`, `in`, `matches`, `has_numbers`, `len`, `is_null`; `same_as` compares with the same field at a snapshot |
| `state_equals` | Equal to a snapshot within tolerance, optionally with `"inspect": true`, `"ignore": [...]` and `"match_names": false`. Used for undo, redo, round-trips and rotate-and-back. |
| `unchanged_except` | Nothing but the listed selectors changed since a snapshot. Catches side effects such as K9 and K15. |
| `tool_called` / `tool_not_called` / `max_tool_calls` | Over the turn's executed calls, not counting `search_tools` |
| `no_tool_errors` / `tool_error` | No call failed / a given call failed (an `Error...` string, a flagged call or an `{"error": ...}` dict) |
| `tool_result` | A result matches a number (with tolerance), a set of names, or a JSON path, e.g. `analyze_graph` `path == [A,B,C,D]` or `cost == 4`. It checks the tool's last call, or call `index`; with `any: true`, any one of its calls may match. With `live_optional: true`, a live turn that answered in text without calling the tool skips the check, for questions a model may answer from the canvas text; the loader requires an `answer_mentions` check with `matches` in the same user turn, which then judges the answer. A call that was made must still match, a turn with no answer text (stopped at `max_requests`, cut short) fails as before, and replay always checks. A retrace of a turn that answered without the tool skips the check too: it re-runs the live calls, and the answer was judged live (answer checks do not run in a retrace). |
| `answer_mentions` | Numbers (`numbers`, tolerance 1e-2) or words (`words`, `names`) in the final assistant text, and with `matches` a regular expression (case-insensitive) the text must contain, to pin a number to its context. MT-01 and AR-03 accept the value later in the sentence that says "area" (a sentence ends at a newline, `;`, `!`, `?` or a `.` not followed by a digit, so working such as "5/2 = 2.5" or "2 × 2 = 4" is allowed), or right before "area" ("2.5 sq units is the area"), and the value must stand alone (not 12.5, -2.5, 2.55 or 40). That accepts "The area changed from 6 to 2.5" and rejects "With A at (2.5, 1), the area is 6"; the known false positive is a wrong value followed by the right one in the same sentence ("The area is not 2.5; it is 6" passes, as does "Its area is 8, since it has 4 equal sides"). `test_scenario_checks.py` runs both scenarios' patterns over right and wrong answers. Model quality only; skipped outside live mode. |

**Invariants.** They run after every step of every scenario. A failure is always an app bug, whoever made the calls:

| Id | Invariant | Would have caught |
|---|---|---|
| I1 | Names are unique within a bucket. Clashes across buckets, such as a segment and a vector both named `AB`, are warnings. | K7 name clash |
| I2 | No dangling references: segment, polygon, circle, arc and angle endpoints exist, and areas, plots and graphs name existing objects | orphans after deletes |
| I3 | Derived fields agree with geometry: `circle_formula` and `ellipse_formula`, `_p1_coords`, triangle and quadrilateral `types`, the angle's degrees (inspection), function asymptotes (a listed vertical asymptote must blow up when sampled, or, like log(abs(x)) at 0, grow in size from probes 1e-4 away to probes 1e-7 away on both sides (a steep curve beside a misplaced asymptote grows on one side only), and a translated function's asymptotes must move) | K8, K11, K12, K16, K17, K24 |
| I4 | Tool results tell the truth: a create or delete reported as a success changed the state; a call that did nothing, or failed, did not report success; an error changed nothing; a created object's real name appears in the result | K2, K3 |
| I5 | Undo accounting, judged by what happened rather than by what the calls reported: one assistant reply is one undo step, so a reply that changed the canvas adds exactly one undo entry however many tool batches it ran, a reply that changed nothing (failed, refused or truthful no-op calls, or changes that cancel out) adds zero, and an undo or redo moves the stack by one. An undo or redo call inside a reply first closes the reply's group (one entry if it changed anything) and later changes open a new one; this is followed batch by batch when each batch's canvas is known (replay of a batched reference, retrace) and the batch that undoes does nothing else, and is not judged otherwise. "Changed" is judged as in I4: drawables, the view, the coordinate mode and inspection-only fields such as colour, labels and grid visibility all count. An explicit `load_workspace` that restores the canvas it replaced may add one entry. | K1 |
| I6 | Errors are flagged: a result shaped `{"error": ...}` counts as an error even though `ResultProcessor` does not flag it | K21 |
| I7 | Numbers are sane: no NaN or infinity, and no coordinate above 1e12 in magnitude unless the scenario allows it | K13 |

Some known bugs break an invariant almost everywhere; K1 breaks I5 in nearly every scenario. Such waivers live in one file, `scenarios/known_bugs.json` (`"invariant_waivers": {"I5": "K1"}`), and the report counts those failures as known rather than as app failures. A waived invariant that holds is reported as a pass, never as XPASS, because an invariant can hold in one step and break in the next. When the bug is fixed, the waiver is removed and the invariant becomes a regression guard.

As built, I3 also checks that a circle arc's endpoints lie on its circle and that a function's bounds are ordered, and the loader rejects keys a check type does not accept (so a typo such as `kown` fails the catalogue gate), required keys that are missing (`point_at` without `at`, `moved` without `by`, `tangent_to` anything but a literal Circle selector without `x`, bindings included), relations with the wrong number of selectors, and relation parameters that are missing (`direction` needs `parallel_to` or `perpendicular_to`; `distance`, `length`, `slope`, `area` and `angle_deg` need `value`). I4 checks three things: a batch whose calls all failed changed no drawables; in a batch that changed nothing (drawables, view, mode, colours and grid all as before), every successful mutating call is judged on its own: a bare success result ("Call successful!", True or nothing) fails, and any other result must admit the no-op in so many words (`no`, `not`, `nothing`, `already`, `unchanged` or `empty`, as in "Point 'C' already exists ..." or "Nothing to undo ..."), so one truthful call cannot excuse another's bare success; and a create call whose requested name no object got names the object it did create in its result, or, when it created nothing, explains itself. The naming rule is skipped for batches that also delete, clear, load, undo or redo, since an object created and removed in one batch leaves no trace.

**Tolerances.**

- The default is absolute `1e-9` plus relative `1e-9` for app-computed geometry.
- For values the model computes itself (hexagon vertices, polar conversions), the scenario sets a looser tolerance such as `1e-3`, so a model that rounds to three decimals still passes.
- Sampling checks use at least five sample points, away from any asymptote.

## Run modes

**Replay (`--mode replay`).**

- Runs setup, then every step's `reference` and `do` calls through `runMatHudToolCalls`, and every check and invariant.
- No model, no GPU and no network other than localhost.
- It has two jobs:
  - It is a standalone app regression suite: invariants and outcome checks over realistic call chains.
  - It validates the scenarios themselves. A new scenario must replay green, or carry a `known` mark for each failing check, before it is merged. That proves the checks are correct for a known-good call sequence.
- The whole catalogue (115 scenarios) takes about 50 s.

**Live (`--mode live`).**

- Sends each `user` prompt through `sendMatHudMessage` and waits for the turn to finish. The scenario's `limits` apply, and every stop is recorded as an outcome.
- Runs the same checks and invariants.

**Providers** in live mode:

- `--provider local` is the default. The model is whatever llama-server reports at `/v1/models`, using the same code as the benchmark (`LocalAgentAPI.fetch_models`), and `--models` can pick one. `MATHUD_LOCAL_REASONING_EFFORT` is pinned through `--local-reasoning-effort`, with the benchmark's choices and default.
  - Before the first message, the harness checks that the model id appears under `local_agent` in `/api/available_models`.
  - This check is a spend guard: an unregistered id falls back to the OpenAI provider (`server/provider_lookup.py`), so a stale id could otherwise reach a paid API.
- `--provider openrouter` must be asked for explicitly and needs `OPENROUTER_API_KEY`. It uses the benchmark's guards:
  - `--max-requests`, checked before anything is sent against scenarios × turns × `max_requests` per turn;
  - a hard stop when the running total of `requests` from the turn metrics reaches the cap;
  - no retries, and a `--dry-run` that prints the plan and a cost estimate with the benchmark's `PRICES_PER_MTOK` table (moved into a shared module).
- The harness starts its own server with pinned settings, as the benchmark does:
  - `MATHUD_TOOL_EXPOSURE` (default `search`);
  - `MATHUD_CANVAS_FORMAT` (default `text`);
  - `MATHUD_CANVAS_BUDGET_TOKENS`, `TOOL_SEARCH_MODE`, `MATHUD_WORKSPACES_DIR`, and `REQUIRE_AUTH=false`.
  - These pins let a local `.env` change nothing except `LOCAL_AGENT_BASE_URL` and the key.
  - They are recorded in the run config, so tool exposure and canvas format can be compared across runs.
- Live runs are serial: the server keeps one global conversation (`app.ai_api`), and llama-server serves one model at a time.

**Trace re-execution (`--mode retrace RESULTS`).** Takes the executed calls of a live run, batch by batch from its action traces, and replays them on a fresh session, each turn's batches in one undo group as the chat turn ran them. No model is involved. This is the tool for classifying failures.

## Classifying failures

| Class | Rule |
|---|---|
| `app` | Any invariant fails, in any mode; or an outcome check fails in replay and is not marked `known`. |
| `model` | An outcome check fails live, replay passes, and re-executing the live trace reproduces the same failing state. The model's own calls produce the wrong canvas. |
| `nondeterministic` | Re-executing the live trace does not reproduce the live state, or repeated runs of the same trace differ. This points to app non-determinism (for example force layouts) or to harness timing, and needs investigating. |
| `known` | A failing check marked `known`, or a waived invariant. When a marked check passes: `XPASS`. |
| `infra` | Turn outcome `timeout`, `request_cap` or `not_started`, llama-server unreachable, provider and transport errors, a browser crash, unreadable action traces, and every later turn of that run. Not counted in accuracy. A turn that ends in a client or server error, or that the server `abandoned`, is `app` instead; one that ends at `max_requests`, `truncated` or `filtered` is `model`. |

Two more signals are reported but not classified:

1. **Dropped calls.** Turn metrics `tool_calls` minus `tool_executions`: calls the server dropped because the model used a tool it had not loaded through `search_tools` (`server/tool_loading.py`). The client executes `search_tools` too, so it counts on both sides.
2. **Efficiency.** Executed calls compared with the reference's call count, and tool errors the model recovered from (CON-01 expects one refused `update_point` and a switch to `translate_object`).

## Reporting

Output goes to `logs/scenario_runs/<time>/`, following `logs/canvas_format_benchmark/`:

1. `results.jsonl`: one record per step, appended as it finishes, containing:
   - scenario and step ids, mode, provider, model;
   - the prompt, the executed calls with arguments and results, and the final assistant text;
   - the turn metrics (wall time, time to first token, requests, prompt and completion tokens, tokens/s, `tool_calls`, `tool_executions`, `tool_errors`, outcome);
   - the state and inspection view after the step, and each check with pass/fail, class, expected and actual values.
2. `results.json` and `summary.md` at the end, also on Ctrl+C.
   - The summary has a pass/fail table per scenario and per area, per model.
   - It also shows outcome and invariant pass rates, known and XPASS counts, the smoke subset on its own, mean latency and tokens per turn, and calls against the reference.
   - It ends with a list of failures giving the check, expected and actual values, class, and a link to the saved state and screenshot.
3. `failures/<scenario>__<step>.png` (a full-page screenshot through `capture_screenshot`) and `failures/<scenario>__<step>.json` (the state and inspection view).
4. `--regrade RESULTS_JSON` re-runs every check against the stored states with the current checker and scenario files, with no browser, and writes `results_regraded.json` and `summary_regraded.md`. Useful after a checker fix or a tolerance change.
5. `--dry-run` loads and validates all scenarios, prints the plan (scenarios, turns, estimated requests and cost for OpenRouter) and sends nothing.

## Attach mode

**Attach mode** (`--attach-desktop N`): replay and live runs can play out in the user's desktop window instead of a server and headless Chrome of their own, so a person can watch each reset, setup batch, prompt, canvas and reply. `python mathud_desktop.py --automation-port N` gives the window's WebView2 a DevTools endpoint on 127.0.0.1:N; `cli/cdp.py` drives it (`Runtime.evaluate`, `Page.captureScreenshot`, `Page.reload`), and the runner's `BrowserSession` works through an `AppBrowser` interface that both backends implement, so the live and replay runners are unchanged. Differences from a run of its own:

1. Nothing is pinned. The desktop app runs with the user's `.env`, so `server_env` cannot be applied: the pin options are refused, and the run config records `attached_desktop: true`, `pins_applied: false` and the `unpinned_settings` (tool exposure, canvas format and budget, search mode, reasoning effort, OpenRouter retries, workspace directory, provider keys); `summary.md` and the summary JSON repeat it. Results of an attached run are therefore not comparable with pinned runs unless the `.env` matches the pins.
2. The model guard holds: every model must be registered under the provider in the app's `/api/available_models`, every message names its model, local is the default, and OpenRouter still needs `--models`, the request cap and its dry run. The search-mode and no-retry pins cannot be set on the app's server, so the app reports them (`GET /api/automation_settings`: the effective `tool_search_mode`, `openrouter_max_retries` and `tool_exposure`), and an attached OpenRouter run (like `desktop prompt --provider openrouter`) is refused unless the search mode is `local` and retries are 0; an app too old to report them is refused too. A live run records the reported settings as `server_settings`. A model the server registers but the window's dropdown lacks (the page loaded before llama-server) is added by refreshing the window's model list once (`window.refreshMatHudModels()`).
3. Every scenario resets the window's canvas, undo history and chat (live: also the server conversation; a replay run resets the conversation once at its start, since replay never adds to it), so the run always prints what it will do, asks first unless `--yes`, and refuses while a turn runs in the window. Workspace scenarios are always skipped and `--allow-workspace-writes` is refused (the app's workspace directory is the user's); while the run drives the window, `setMatHudAutomationGuards` makes the window's workspace tools answer with an error, so neither a model nor a retrace can save, load or delete the user's workspaces. The block is applied whenever the app becomes ready and again before every hook that can run tools (a reload, also one from outside, lifts it), and lifted when the run ends. It is a 90 s lease, renewed by those hooks and every 20 s by a turn's status polls: if the CLI crashes or is killed, the window lifts it by itself, and meanwhile the refusal says an automated run blocked the tools and how to lift the block (wait, or reload the window). After a recovery reload the run waits (up to 10 s) for the window's model list to load, and a send refused for a model missing from the dropdown refreshes the list and is retried once; such refusals count no request. Each fitted step's record keeps the fitted view (`fitted_view`), so `--regrade` rebases exactly as the run did: the attached replay of the whole catalogue (77 scenarios) regrades with the same 1493 passing checks. The window is never navigated on open; it is reloaded only to recover from a hang, and closing the session only disconnects. Ctrl+C stops the window's turn before the reports are written; a hook missing after an outside reload waits for the app once and retries; and when the DevTools port refuses connections (the window was closed) the run stops instead of erroring on every remaining scenario.
4. `--pace S` pauses after each step (default 1.5 s attached, 0 otherwise) so each canvas can be seen before the next reset.
5. `--fit-view` (the default when attached; `--no-fit-view` turns it off; refused without `--attach-desktop`, so headless runs never fit) calls `fitMatHudView` after setup and after each step, once the step is graded, recorded and its failure artifacts saved, then pauses. The scenarios draw within a few units while the default view spans about +-400, so without it the drawings are too small to see. The fit changes only the view, but the next step starts from it, so the grader's baseline is rebased (`ScenarioGrader.rebase_view`): the invariants' previous canvas and any snapshot taken at the step just graded become the fitted canvas (same drawables, fitted view). Taking the baseline after the fit, rather than leaving the view out of comparisons, keeps I4 and I5 (which count a view change as a change) and `state_equals ... view: true` exact: without the rebase, a batch that changes nothing after a fit fails I5. Undo restores only the view parts a step changed, so an undone step keeps the fitted view, consistent with the rebased snapshots. Scenarios that set or check the view (the `view` tag, a `zoom`, `set_coordinate_system` or `set_grid_visible` call, or a check that reads the view: CV-01, CV-03, CV-05, CV-06, GEO-05) are never fitted, because a fit would change what they test (CV-06 expects a repeated zoom to be a no-op; CV-03 expects undo to restore its own zoom). So are scenarios whose steps call tools that read the view: `find_function_features` without both bounds (it searches the visible x range), `generate_graph` with vertices lacking coordinates and no `placement_box` (it lays them out in the visible view), and checks of a label's `reference_scale_factor` (the zoom at the label's creation). No catalogue scenario has such a call today. In a live run the model then sees the fitted view in its canvas summary; the run config records `fit_view: true` and `summary.md` says so. With fitting on, the attached replay of the whole catalogue passed (77 scenarios, 4 workspace scenarios skipped) and so did the smoke subset.

6. One undo step per reply holds in attach mode as headless: a reference given as batches, and a retraced live turn, run in one undo group through `runMatHudToolCalls` option `turn`, inside one step, so the view is fitted only after the group has closed. `fitMatHudView` adds no undo entry (`Canvas.zoom` does not archive) and is refused while a chat turn runs; a fit made while a hook-opened group is open would not belong to the group either, since only the view changes inside a tool batch (`mark_batch_view` / `note_batch_view`) are the group's. `rebase_view` gives the next step a fitted starting view, and I5 compares a turn's start and end views (and, after an undo inside the turn, each batch's) from there, so the fit is never counted as the turn's change.

Checked end to end on Windows 11 with a window of its own (`--port 5110 --automation-port 9301`, scratch `LOCALAPPDATA`) and a scripted stand-in for llama-server: the DevTools endpoint listened on 127.0.0.1 only; `desktop prompt` took 1.2 s for a three-request turn and the prompt, reply and point showed in the window; an attached replay of the whole catalogue with `--pace 0` ran 77 scenarios (4 workspace scenarios skipped) in 6.5 s, all passing, against about 30 s for headless Chrome; an attached live run of GEO-01, CON-01 and MT-01 to MT-04 graded every turn (1.2 s each with the stand-in). An attached live run on the real local model is still to come.

## Known bugs

All 32 app bugs the scenarios found (K1 to K32) are fixed, and their checks stay as regression guards. A new one gets the next number in `scenarios/known_bugs.json`, and each check that fails because of it is marked `"known": "K<n>"` until it is fixed. The loader refuses a scenario that marks a bug listed there as fixed. Bugs found by reading the code, without a scenario yet, are in [`Known Gaps.md`](../Known%20Gaps.md).
