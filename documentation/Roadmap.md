# MatHud — Roadmap

## Direction

MatHud is a personal workbench for exploring mathematics with an AI assistant: the user describes intent in chat, the model executes tool workflows, and the canvas shows the result.

The long-term goal is the name: a mathematical **heads-up display** that looks at a real situation, models it mathematically, and explains it, by voice and with drawings over what the user sees, on smart glasses or in VR, in 3D as well as 2D. This app is the prototype and foundation for it: a desktop and web app now; Android is the next platform, then glasses and VR. 3D comes to this app first (after 2D dynamic geometry, independent of Android), then carries over to the HUD. It may be rewritten in another language or stack along the way, so what must carry over is the design (the AI-first operating model, the tool contract, math-only drawable models, the scene state shared by user and model, checked math, the saved-state schema and the scenario catalogue), not this code; `documentation/Project Architecture.txt` lists where each part lives. Everything below is a step toward the HUD; [The path to the HUD](#the-path-to-the-hud) shows which phase builds which part.

Near-term goals:

1. **Correct math** — tools must not return silently wrong answers.
2. **One stable, unified app** — start one thing, get a window; works offline with a local model.
3. **Model workbench** — run the same explorations against several models (default: local) and compare quality, speed, and tool-use reliability.
4. **Exploration power** — parameters, curve analysis, implicit curves, dynamic constructions.
5. **Explanation** — the AI shows a result step by step over the canvas, without changing it: fades and highlights objects, adds temporary marks, reveals steps in order, reads them aloud, replays what it built.

UI gestures remain secondary unless they directly support AI workflows.

**Scope: practical math, from the scientific graphing calculator tradition.** This is one of the things that set MatHud apart from other math apps. MatHud grows out of the scientific and graphing calculator, not toward every advanced field of mathematics. The yardstick is the graphing calculators people use (TI-84 Plus CE, Casio fx-CG50, NumWorks, Desmos); features found only on CAS handhelds (TI-Nspire CAS, HP Prime) need a practical reason of their own. A feature belongs when a graphing-calculator user would expect it, or when a real-world problem the HUD should explain needs it (measuring, fitting data, rates, probabilities, geometry of real objects). Advanced math for its own sake (research-level topics, constructions that only matter inside geometry theory) stays parked in Part B however interesting it is. Exploration items below marked *(parked: scope)* fail this test: they keep their numbers but are not scheduled (parked by V, 2026-10-16).

This file has two parts. **Part A** is the committed roadmap for this project, in priority order. **Part B** collects ideas that are interesting but optional — future work, or better suited to a separate app. Two earlier, longer versions are kept unchanged: [`archive/Roadmap_2026-12_full.md`](archive/Roadmap_2026-12_full.md) describes every finished feature in detail, and [`archive/Roadmap_2026-09_full.md`](archive/Roadmap_2026-09_full.md) has step-by-step breakdowns of every Part B item and an index of possible spinoff apps.

Items marked *(GeoGebra-inspired)* come from a concept review of the GeoGebra source. GeoGebra is GPL-licensed: implement these from the named public algorithms, never by porting its code.

## The path to the HUD

A HUD that explains real problems needs the abilities below. MatHud builds them on the desktop first, where each can be tested and measured, and keeps one core throughout: deterministic tools, a scene state that the user and the model both see, and checked results. That core, together with the scope rule above (practical math from the graphing calculator tradition, aimed at real problems), is what sets MatHud apart: general assistants (ChatGPT, Claude, Gemini) now draw interactive math visuals, but those are not checked and not fed back to the model as state it can build on, while GeoGebra's suite and research tools reach well beyond practical math. A HUD that people act on needs persistent, inspectable, correct state and math chosen for real problems. MatHud also runs on local models and measures itself with its scenario suite. The README's Vision section lists these differences.

| What the HUD needs | Why | Built by | State |
|---|---|---|---|
| Understand intent from speech | On glasses, conversation is the main input | AI-first chat and tool layer, `search_tools`, providers (done); speech input (A3.6) | chat done, speech open |
| Correct, checked math | A wrong answer laid over the real world misleads | A0 audits, CAS reliability (A1), the math set (A2, done), the step checker (A1) | mostly done |
| A scene the AI can reason over | The model must know exactly what is there and how it relates | canvas text state and change reports (done), named datasets (A2.20), dynamic geometry (A2.11, A2.12, A2.16; done) | partly done |
| Explain visually and aloud | The HUD's job is understanding, not only answers | explanation layer (A3), Kokoro read-aloud (done) | current direction |
| Model real situations | Problems come from the world, not typed equations | photo to math (A4): underlay, calibration, AI-assisted extraction | planned |
| Run on small, local models | Glasses need low latency, privacy and offline use | LocalAgent and the model workbench (A1) | in progress |
| Follow live, changing input | The world moves, and the drawings must follow it | parameters and sliders (A2.1, done), dynamic geometry (A2.11, done), then a live camera (Part B) | started |
| 3D as well as 2D | The world is three-dimensional; a HUD or VR scene needs 3D objects and views | Part B: 3D models, graphing and camera, as another renderer over math-only models | after 2D dynamic geometry |
| Other platforms | The HUD runs on a phone first, then glasses and VR | desktop shell (done), Android (Part B), then the wearable HUD; possibly in another stack | later |
| A wearable display | The last step | Part B: AR overlay, world anchoring, gaze, voice-first; VR | long term |

Stages, each useful on its own:

1. **Workbench** (now): correct math on a desktop canvas, with local models, measured by the scenario suite; data arrives as named datasets.
2. **Explainer**: the AI walks through a result step by step on the canvas and reads it aloud.
3. **Live scenes**: constructions follow changing inputs (sliders, dynamic geometry).
4. **Real world**: a photo becomes a calibrated model (A4), then a live camera on a phone or tablet (Android).
5. **HUD**: the same tools and explanations, in 3D as well as 2D (3D arrives in this app first), drawn over the world on glasses or placed in a VR scene.

---

## Completed

Finished work in one line each. How each feature works is in the code and in [`Project Architecture.txt`](Project%20Architecture.txt), its small known limits are in [`Known Gaps.md`](Known%20Gaps.md), and the full descriptions as they stood are in [`archive/Roadmap_2026-12_full.md`](archive/Roadmap_2026-12_full.md).

- **Foundation:** strict tool-argument validation, `search_tools` as the default tool-discovery path, action traces, several providers (OpenAI, Anthropic, OpenRouter, LocalAgent as default), text-to-speech, CI (server and browser tests, lint, scenario replay; a failure in any of them fails the build).
- **A0 Stabilization (September and October 2026):** math correctness fixes and audits, lossless workspaces, one tool result per call, a compact text canvas for the model, one undo step per reply, unique names, a canvas backup in the browser.
- **A1 Desktop app and workbench:** native window, vendored libraries (works offline), browser-side snapshots, per-response metrics, the scenario suite (replay in CI, live, retrace), chat saved with workspaces.
- **A1 CAS:** SymPy on the server as the only symbolic engine, every result checked numerically; inequalities, Taylor polynomials, partial fractions, closed-form sums, systems, and the step checker for expressions, equations, inequalities and rearranged formulas.
- **A2 Math feature set (October and November 2026):** see the ticked items in A2.
- **Project review and refactor pass (December 2026):** the review's bugs fixed (#143 to #145), then #146 onward: dead code and outdated documents removed; the client in folders by topic; routes, providers, tool definitions, tool search, math utilities, polygons, managers and workspace restore split into small modules; tools bound straight to their managers.
- **Looked into and dropped:** OpenAI OAuth (subscription and API billing are separate systems).

---

# Part A — This project

## A0. Stabilization (done)

Open follow-ups:
- The `/test` command and the model's `run_tests` tool still run the client suite in one block, which freezes the tab and can exhaust its memory (the Run Tests button and the CLI yield between test classes since December 2026). They should use the asynchronous run too.
- Tune the local canvas budget (`MATHUD_CANVAS_BUDGET_TOKENS`) to the model's context size.
- **Long chats:** nothing trims a long conversation, so it overflows a small model's context. Needs a rule for what to drop or summarize (dropped turns are only noted when a saved chat is restored).
- **A default cap on requests per turn:** a paid model stuck in a tool loop runs on; only the scenario runner sets a cap today.
- **Redraw and undo speed:** each change redraws the whole scene, and an undo step copies every drawable.
- Let mypy resolve the client's imports between its own modules; today they count as `Any`.

## A1. Unified app and model workbench

### Single desktop app
Done: `mathud_desktop.py` opens a native window, works offline and starts in about a second. Open:
5. **Packaging** (later): PyInstaller one-folder build + Start-menu shortcut.

### Model workbench
1. ~~**Per-response metrics**~~ Done.
2. **Benchmark suite (CLI):** *(built)* a curated set of math prompts with machine-checkable expectations (canvas state or tool results), run against a list of models; outputs a comparison table (accuracy, tool-call validity, speed). Builds on the existing tool-discovery benchmark and action traces. Guide: `documentation/development/agentic_scenario_testing.md`.
   - Open: a live run of the whole catalogue, and the same run on a second model for a side-by-side table.
3. **Side-by-side mode:** send the same prompt to two models (pairs naturally with tabs, A3).
4. **Local-model tuning:** tool descriptions and search-first prompts tuned for small local models; measure with the suite. LocalAgent now sends a reasoning effort (`chat_template_kwargs.reasoning_effort`, default `medium`, `MATHUD_LOCAL_REASONING_EFFORT`): without it Qwen3.8 27B thought to the 16,000-token limit on a trivial question. The live smoke runs also tuned local tool-search ranking (graph tools for graph requests, vl3c/MatHud#105).
5. **Small-model reliability** (from the October 2026 landscape survey):
   - *Variant scenarios*: several versions of a scenario with random coordinates or coefficients, reporting each model's worst-case accuracy (DynaMath found worst case far below average). Replay needs templated reference calls; otherwise variants run live only.
   - *"Does the canvas help?"*: Visual Sketchpad-style geometry and graph tasks run with and without the canvas on the local model, building on `scripts/benchmark_canvas_formats.py`. A measured answer to the project's central claim.
   - *Construction benchmarks*: a subset of GeoBuildBench (natural language to construction, graded by constraints) as live scenarios.
   - *State, then verify*: the model states the relations it intends ("AB ⟂ CD") and `inspect_relation` confirms them after building; a scenario rule first, a prompt habit later.
   - *Error hints and tool companions*: a known-pitfall hint on common tool errors, and `search_tools` returning the tools usually called together, to save round trips.

### CAS reliability
SymPy on the server answers, and the browser checks each answer numerically. Open:
1. Statistics leftovers: Spearman's r, the sums (Σx, Σx², Σxy), frequency lists, the aliases `stdevp`/`varp`, and math.js's `stdev([5])` = 0.
2. Symbolic ODE solving (optional, V, 2026-10-16).

### Conversation persistence
Done: a workspace carries its chat, and switching providers hands the conversation over. Open: summarize dropped turns instead of only noting them, and send earlier tool calls to the Responses API as `function_call` items (with encrypted reasoning items) instead of text, after a check against the live API.

## A2. Exploration features

Numbered by topic. The math feature set of October 2026 is complete. Dynamic geometry (11, 12, 16) is done too, apart from dragging points with the mouse. Optional, as wanted: adaptive plotting beyond the correctness pass, calculus visuals, slope fields, conic analysis, tangent constructions, a table of values, more distributions (gamma, beta, log-normal, hypergeometric, negative binomial), more tests (two-sample F, ANOVA, regression t, exact binomial, Wilson intervals, sample size), self-intersections of one curve. Parked by the scope rule (V, 2026-10-16): 5-point conics, pole/polar, circle inversion, phase portraits, vector fields, curvature and point sets.

1. ~~**Parameters and sliders**~~ Done (#138, #141).
2. ~~**Roots, extrema, inflection points, intersections of plotted functions**~~ Done. Open: self-intersections of one curve, and intersections with implicit curves.
3. ~~**Plot correctness pass**~~ Done (#140). Open: the same jump test and bisection for parametric and polar curves *(GeoGebra-inspired)*.
4. ~~**Polar plots** `r(θ)`~~ Done (#132).
5. ~~**Adaptive numeric integration and arc length**~~ Done (#136).
6. **Calculus visualizations** *(GeoGebra-inspired)* — Riemann sums (left/right/mid/upper/lower/trapezoid) as a grouped composite, Taylor polynomial overlay at a point (the polynomial comes from `taylor_polynomial`, and plots with `draw_function`), slope triangle; these explain textbook calculus. Curvature and the osculating circle are *(parked: scope)*.
7. ~~**Implicit curves `F(x,y)=0` and inequality shading**~~ Done (#139).
8. **General conics** *(GeoGebra-inspired)* — conic through 5 points, classification (ellipse/hyperbola/parabola/degenerate), foci, directrix, eccentricity, asymptotes, pole/polar, tangents from a point. Renders via parametric or implicit plotting. Analysis of a typed conic (classification, foci, vertices, directrix, eccentricity, asymptotes, tangents from a point) is on graphing calculators (fx-CG50 Conic Graphs, the TI-84's conic app) and is optional, as wanted; the conic through 5 points and pole/polar are *(parked: scope)*.
9. **Circle inversion and tangent constructions** *(GeoGebra-inspired)* — reflect in a circle (lines/circles map to lines/circles), tangents from an external point, common tangents of two circles. Tangents are practical (belt and pulley lengths) and optional, as wanted; circle inversion is *(parked: scope)*.
10. **Slope fields and ODE solutions** *(GeoGebra-inspired)* — direction field for `y' = f(x,y)`; solution curves via Dormand–Prince RK5(4) with adaptive step; phase portraits for 2D systems; vector fields on the same base. Slope fields and solution curves are on the TI-Nspire and in GeoGebra (not the TI-84 or Desmos) and are optional, as wanted, for rates-of-change problems; phase portraits and vector fields are *(parked: scope)*.
11. **Dependent (dynamic) constructions** *(GeoGebra-inspired)* — midpoints, perpendiculars, bisectors, parallels, circumcircles and incircles follow the points they are built on, and placed intersections, tangents and normals follow their curves (done; limits in [Known Gaps](Known%20Gaps.md)). Optional: roots and extrema placed by `find_function_features`, and intersections on parametric and polar curves.
12. ~~**Loci and points on paths**~~ *(GeoGebra-inspired)*: done. Points stay on a curve, by a number or a slider (`create_point_on_curve`), and the path of a dependent point is traced as a slider or a point on a curve moves (`trace_locus`). Open: envelopes (the family of lines or circles that move), and points and intersections on a path.
13. ~~**Probability distributions, hypothesis tests and confidence intervals**~~ Done (#134, #135).
14. ~~**Sequences, iteration, cobweb diagrams**~~ Done (#137).
15. ~~**Linear algebra hardening**~~ Done.
16. ~~**Relation checks "in general"**~~ *(GeoGebra-inspired)*: done. `inspect_relation` with `in_general` moves what the objects are built on to random places and checks the relation there. Open: polygons that keep their type (any rectangle, any isosceles triangle).
17. **Point-set geometry** *(GeoGebra-inspired; parked: scope)* — Delaunay (Bowyer–Watson), Voronoi as its dual, TSP tour (nearest neighbour + 2-opt).
18. ~~**Scatter plot, histogram with binning and box plot**~~ Done (#133).
19. ~~**Custom-model regression**~~ Done (#142).
20. **Named datasets** — attach or paste a CSV once, show it as a table, and let the statistics, regression and plot tools take the dataset's name instead of every number in every call (which costs tokens and invites copying errors). Done: the datasets themselves, saved with the workspace and shown in the canvas text by their figures, and the tools that create, read and edit them and compute columns. Also done: the Data tab in the chat column, with attached files, pasted tables and editing by hand, and columns in the statistics, regression and plot tools (`heights.weight where sex = F`), which name the plots and fits that are out of date after an edit. Open: plots and fits that follow an edit on their own (with a design of its own). Absorbs Part B's tabular data workflow.

## A3. Explanation, UI and workflow

**Explanation layer** — the current direction (stage 2 of [the path to the HUD](#the-path-to-the-hud)). MatHud can build and compute but has few ways to *show* a result step by step; every AI-first tool that explains well (GeoGebra's construction protocol, OpenMAIC's spotlight and laser actions timed to speech, narrated explanation agents) has this layer. Explanation mode (4 and 8) comes first; its design, decisions and build plan are in [`development/explanation_mode.md`](development/explanation_mode.md). Then turn replay (9), visible checks (10), lasting styles (7), export (3), click to reference (11). Each is one tool call where possible, so small local models can use it.

1. ~~**Math symbol input for the chat box**~~ Done (#70).
2. **Tabs for parallel problems** — each tab holds its own canvas state, chat history, and selected model. Implement by swapping state through the workspace serializer (depends on the A0 round-trip fixes) rather than running multiple `Canvas` instances; AI tools `create_tab`, `switch_tab`, `list_tabs`. Enables side-by-side model comparison (A1).
3. **Export** — canvas to PNG/SVG; session (chat + results) to Markdown/LaTeX.
4. **Highlight and annotate** — part of explanation mode (8): marks that point at objects and label them for one step (replaces the earlier list of 11 temporary-drawable types).
5. **Dark mode.**
6. **Speech input** (TTS output already exists). With highlights and read-aloud it gives "talk and point", locally; on glasses it is the main input.
7. **Lasting object style and visibility** — hide/show, dashed or dotted lines, width and opacity for any drawable ("construction lines dashed, result solid"), as a real change to the drawing. Explanation mode fades and hides on a copy instead, so it does not need this. There is no per-object hide/show, line style or width today (tools take `color`; areas also take opacity, labels font size and rotation). Hide/show needs a new `visible` flag: `is_renderable` cannot serve, because triangles, polygons, graphs and most plots are drawn through their parts (segments and points, or bars, curves and areas), so hiding or dashing a polygon acts on parts another object may share. Dashes and widths are new in Canvas2D (the frozen SVG renderer may ignore them), and each style must reach saved state, workspaces, the canvas text and undo.
8. **Explanation mode (walkthrough)** — being built in five pull requests ([design and plan](development/explanation_mode.md)); the first two are done: the stage, the tool, the bar, Show me and Replay. Open: checked numbers and temporary curves, Explain again, playing and reading aloud. One tool call, `show_explanation`, gives an ordered list of steps, each with a sentence, the objects to keep bright and temporary marks. They are drawn on a copy above the canvas, so switching it off gives back the canvas exactly as it was. The first version shows why a result is true; steps will be read aloud with Kokoro.
9. **Turn replay** — step through what a turn built (GeoGebra's construction protocol). Undo groups are one per turn, so replay uses the per-batch action traces and `replay_trace` (`managers/action_trace_collector.py`), re-executing older traces from the state archived in the turn's undo group; explanation mode's bar can show the steps. Traces live in memory only (newest 100 batches), so the first version covers the current session; replay after a reload needs trace persistence. Replaces Part B's construction history timeline.
10. **Visible checks** — mark each CAS result "checked numerically" or "unchecked". A result the check cannot decide passes today with no mark, so each CAS method reports three states (passed, failed, undecided), using the stricter check built with the step-equivalence checker.
11. **Click to reference** — clicking an object puts its name into the chat input ("selected: A, c1"), so the user can say "make this one dashed". Extends the double-click that already inserts coordinates; needs hit-testing, which the client does not have yet.

## A4. Photo to math (real-world problems)

Goal: take a photo and let the AI model a real problem in it mathematically — measurements, trajectories, areas, angles, perspective — not just describe it.

1. **Photo as a canvas underlay** — place an image behind the math canvas with an adjustable transform (scale, rotation, offset); it pans/zooms with the canvas.
2. **Calibration** — the user or AI marks a known length (reference object) to set real-world scale; optional 4-point perspective rectification (homography) for photos of planar surfaces.
3. **AI-assisted extraction** — a vision-capable model proposes points/segments/curves on the calibrated image as normal drawables; the user confirms or adjusts; then regular tools compute (areas, angles, curve fits for trajectories, etc.).
4. **Worked-problem flow** — "how tall is this tree", "what's the area of this room", "fit the ball's path" as benchmark prompts in the model workbench.

Heavier segmentation (SAM) and OCR pipelines are in Part B; modern vision models cover most of this without them.

This is stage 4 of [the path to the HUD](#the-path-to-the-hud), and it rests on the stages before it: extraction produces ordinary drawables and datasets, dynamic geometry keeps the model consistent when a calibration point moves, and the explanation layer presents the answer. Solving a photographed homework problem is not the goal (Photomath, Mathway and Symbolab do that); turning a real scene into a calibrated, checkable model is what no product found does.

---

# Part B — Optional / future / separate projects

Not scheduled. Worth revisiting once Part A is solid, or better built as a separate app. Detailed step lists for these items, grouped into spinoff app ideas, are in [`archive/Roadmap_2026-09_full.md`](archive/Roadmap_2026-09_full.md).

### Platform
- **Android app** — the next platform on the way to glasses (live camera, stage 4 of [the path to the HUD](#the-path-to-the-hud)); likely a thin client to a desktop/remote MatHud server, or a WebView wrapper once the desktop shell (A1) exists, or a native rewrite.
- PWA, touch/stylus input, shareable links, notebook-style cell mode.
- **MatHud as an MCP server**, so any agent (Claude Code, Codex) can use the canvas as a visual sketchpad; community GeoGebra MCP servers show the demand.
- Accessibility baseline: ARIA live regions for answers, and the canvas text summary as a screen-reader alternative.

### Advanced image analysis
- Server-side Meta SAM segmentation (point/box/text prompts), segment-to-canvas projection.
- Shape detection (OpenCV), math OCR (pix2tex-class models), curve fitting from images.
- Live camera mode on a phone or tablet: the A4 pipeline on a video stream (stage 4 of [the path to the HUD](#the-path-to-the-hud)).
- Physics from images: trajectories from video frames, structural geometry, symmetry/pattern detection, perspective geometry.

### Canvas and workflow
- Reusable macros and analysis templates (the construction history timeline is now A3.9).
- Session snapshots with diff/restore, "what changed" summaries, command palette.
- CSV export, plotting from table columns (CSV import is now A2.20, box plots are done with A2.18, residuals come with A2.19).
- Numerical-methods visualizations (Newton iterations, bisection steps).
- Graph workflows: random/complete generators, edit tools, algorithm playback.
- Heatmaps.

### 3D
- 3D graphing, shapes, constraints, camera navigation — in this app (desktop first), after 2D dynamic geometry, as another renderer over math-only models; then it carries over to glasses and VR. Part of the long-term vision, not an optional extra; it is in Part B only because it is not scheduled yet.

### Collaboration and education
- Real-time collaborative sessions, teacher/student mode.
- Guided lessons, quiz/challenge mode, step-by-step animation mode.
- AI-initiated suggestions, multi-turn planning UI.
- Optional "guide me" mode (hints first, the answer on request) for learning; studies found unrestricted AI help raised practice scores but lowered exam scores.

### Wearable HUD (long-term vision)
Stage 5 of [the path to the HUD](#the-path-to-the-hud): the tools, scene state and explanation layer built in Part A, drawn over the world on glasses, or placed in a VR scene.
- AR canvas overlay: world-anchored objects, ghosted solutions, live measurement lines, construction guides.
- Continuous scene understanding: live camera analysis, real-time segmentation, material recognition.
- Voice-first interaction: wake word, spatial audio, gaze-anchored context, dictation.
- Live analysis modes: structural, trajectory, surveying, symmetry, optics.
- Educational, practical/professional (navigation, cooking, fitness, DIY, astronomy) and social/multi-user AR.
- Architecture: edge compute, spatial anchors, gaze/gesture input, low-latency vision, battery-aware modes, privacy controls.

### Other parked topics
- Advanced math parked by the scope rule (see Direction; parked by V, 2026-10-16): conics through 5 points and pole/polar (A2.8), circle inversion (A2.9), phase portraits and vector fields (A2.10), curvature and osculating circles (A2.6), point-set geometry (A2.17).
- Truth tables and boolean algebra.
- Financial mathematics (compound interest, annuities, amortization).
- Q-Q / P-P plots, cumulative frequency tables.

### Dropped
- WebGL renderer parity (renderer removed).
- Semantic snapping, tolerance-policy management, conflict handling, resolution traces (depended on a snapping system that was never built; revisit only if direct-manipulation UX becomes a goal).
- Coordinate readout HUD overlay (tool results and canvas state already give the AI coordinates).

---

## Milestones

| Milestone | Focus | HUD stage |
|---|---|---|
| **1 — Stable** ✓ | A0 complete: known math bugs fixed, workspace round-trip, tool-result plumbing, canvas-state format, renderer fixes and speed | 1 |
| **2 — Unified app** ✓ | Desktop shell ✓, vendored libs ✓, client-side snapshots ✓, per-response metrics ✓, chat persistence ✓ | 1 |
| **3 — Workbench** | Benchmark suite (built; full-catalogue runs open), CAS audit ✓, side-by-side comparison, local-model tuning, small-model reliability (A1) | 1 (small local models are what the glasses will run) |
| **4 — Math complete** ✓ | The math feature set (A2), then the project review and refactor pass ✓ | 1, 3 |
| **5 — Data** | Named datasets (A2.20) | 1 |
| **6 — Explain** | Explanation layer: explanation mode, turn replay, visible checks, lasting styles, export, click to reference (A3); speech input (A3.6, already on the Roadmap) fits here | 2 |
| **7 — Dynamic geometry** ✓ | Dependent constructions, loci, relations "in general" | 3 |
| **8 — Photo to math** | Image underlay, calibration, AI-assisted extraction | 4 |
| **9 — 3D, live camera and HUD** | Part B: 3D in this app (can start any time after dynamic geometry, independent of Android), Android with a live camera, then the wearable HUD and VR | 4, 5 |

Alongside, as wanted: tabs, dark mode, packaging, and the optional exploration items listed under A2's build order.
