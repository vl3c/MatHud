# Adding a New Drawable

Follow the sections in order. `server_tests/test_drawable_wiring.py`, `test_plot_kinds.py`, `test_plot_table_guards.py` and `test_tool_signatures.py` catch most missing steps (restore, rendering, canvas text, tools); a test class that is not registered is not caught.

## AI-First Requirement
Before implementation, define how the drawable is created/updated/deleted through AI tool calls and how outcomes are explained back to the user in chat. HUD rendering should reflect AI actions deterministically.

## 1. Define Core Constants
1. Create any styling defaults or limits in `static/client/constants.py`.
2. Update `rendering/style_manager.py` if the renderer needs access to the new constants.

## 2. Implement the Drawable Model
1. Add the drawable class under `static/client/drawables/`.
2. Inherit from `drawables.drawable.Drawable` and provide:
   - A comprehensive docstring that describes the drawable's purpose.
   - Required attributes (positions, radii, etc.) with validation.
   - `get_class_name`, serialization via `get_state`, and deep copy logic.
   - Optional helpers for transformations (`translate`, `rotate`) when required so canvas operations behave consistently.
3. Ensure the class remains free of rendering-specific code.
4. For complex drawables with sub-components, place data classes in separate files under `static/client/drawables/` for clarity and reusability.

## 3. Extend Managers and Containers
1. Update `DrawablesContainer` with a convenience property returning instances of the new class.
2. Implement a dedicated manager in `static/client/managers/` for create/delete/retrieve operations.
3. Create the manager in `DrawableManager.__init__`. Callers reach it directly (`canvas.drawable_manager.circle_manager.delete_circle(...)`); `DrawableManager` has no pass-through methods.
4. Add undo/redo archiving in manager methods before mutating state, and end them with `redraw_if_enabled(self.canvas)` (`managers/redraw.py`).
5. When a drawable depends optionally on a parent (for example, circle arcs that can reference an existing circle or stand alone), update dependency cleanup paths so removing either the parent shape or a shared point also removes the child drawable.
6. Write the restore function of the new drawable type in `static/client/workspace/restore/`, including any nested sub-components that need reconstruction (it raises when the saved item cannot come back), and add its saved bucket to `RESTORE_STEPS` in `canvas_restorer.py`, after everything it is built on. Args that hold an expression join `EXPRESSION_ARGS` in `static/client/workspace/saved_notation.py`.

### A New Plot Kind or Distribution
1. A plot kind is one `PLOT_KINDS` row in `static/client/managers/plot_kinds.py` (builder, materialize and delete method names on `StatisticsManager`), plus a formatter spec in `server/canvas_state_formatter.py` and `cli/scenarios/geometry.PLOT_TYPES`.
2. A distribution is one `DISTRIBUTIONS` entry plus its name in `DISTRIBUTION_TYPES` (`server/tool_definitions/distribution_schema.py`, the enum of both distribution tools). A new parameter joins `SHARED_PARAM_NAMES` and the shared `distribution_params` schema.
3. A kind that derives drawables other than Bars also needs the save-time Bar drop and the Canvas pruning changed.

## 4. Register the Tools
1. Bind each tool to its manager method in `FunctionRegistry`, with the method's parameters named as in the tool's schema.
2. A null argument means "not given", so the method must accept `None` where the schema allows null.
3. `Canvas` gets no pass-through method. The ones it still has (`create_point`, `get_segment_by_name`, ...) are there because other app code uses them.

## 5. Update AI Function Definitions
1. Add JSON schema entries for the create command (and an update command, if it has one) to the category's file in `server/tool_definitions/` (a new category also joins `server/functions_definitions.py`), and the tools to `server/tool_search/categories.py` and to one of the lists in `static/client/tools/tool_kinds.py` (`server_tests/test_tool_wiring.py` checks it).
2. Document required parameters, optional styling, and validation limits (length, ranges, etc.).
3. If server-side tools need access to client constants, mirror any new values through `server/mirror_client_modules.py` and import them from there so the schema stays in sync with the Brython defaults.
4. Deleting needs no new tool: add the class to `DELETABLE_CLASSES` in `static/client/tools/delete_tool.py`, and for a new object type its manager method to `_deleters` there and the type to the `object_type` enum and the description in `server/tool_definitions/deletion.py` (`server_tests/test_delete_tool.py` checks these).
5. Give the new saved bucket a formatter spec in `server/canvas_state_formatter.py` (`_BUCKET_SPECS`), so that the model sees the drawable in the canvas text.

## 6. Implement Rendering Support

### New Rendering Logic
1. Create a helper in `rendering/shared_drawable_renderers.py` that transforms math-space values to screen-space primitives.
2. Add it to `_HELPERS` in `rendering/cached_render_plan.py` under the class name `get_class_name` returns. Its `ViewMode` says when a cached plan must be rebuilt instead of reprojected: `FIXED` (never), `SCALE` (on zoom), `SCALE_BUCKETED_OFFSET` (also on pans past half a screen) or `SCALE_OFFSET` (also on every pan). Both renderers draw every class listed in `_HELPERS`; nothing else needs registering.
3. Add constants to style manager or adapters if special handling is required.

### Reusing Existing Rendering Logic
If the new drawable shares rendering behavior with an existing type, give its class name the existing helper in `_HELPERS` and populate the properties that helper reads.

### Drawables Drawn by Their Parts
Polygons, graphs, distribution plots and bar plots have no helper: their segments, points, functions and bars are drawn instead. A new drawable like that goes on `DRAWN_BY_PARTS` in `server_tests/test_drawable_wiring.py`, which fails for a drawable class that is on neither list.

## 7. Add Tests
1. Introduce unit tests in `static/client/client_tests/` covering:
   - Drawable validation and state serialization.
   - Manager operations (create/delete with undo archiving).
   - Rendering helper behavior via `SimpleMock` primitives.
2. Add the saved bucket to `EXPECTED_DRAWABLE_KEYS` in `client_tests/test_workspace_round_trip.py`, with an example in its scene.
3. Import each new test class in `static/client/client_tests/tests.py` and add it to the list `_get_test_cases()` returns; without both the browser runner never runs it.
4. Update or create integration tests if the drawable interacts with existing shapes.

## 8. Update Documentation
1. Add prompts to `documentation/Example Prompts.txt`, and list the capability in `README.md` if users should know about it.
2. Update `documentation/Roadmap.md` when the work was listed there, and put small known limits in `documentation/Known Gaps.md`.

## 9. Verify Locally
1. Run the client tests in the browser runner: `python -m cli.main test client --start-server --timeout 1200` (pytest cannot run them).
2. Run the server tests: `python -m cli.main test server`.
3. Launch the app and confirm the drawable renders, survives undo, redo, saving and loading, and appears in the canvas text the model reads.
