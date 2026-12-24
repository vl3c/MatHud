# Explanation mode: design and plan

Status: designed on 2026-12-24 and being built; section 8 is the build plan. Parts 1 and 2 are built: ask "show me why", or press Show me under an answer. Checked statements, temporary curves, Explain again and Play with reading aloud are still to come, and what the text says about them is the plan. Revised after a technical and a UX review, and checked by a prototype in the real app. It covers items 4 (highlight) and 8 (walkthrough) of Roadmap A3. Item 7 (lasting style and visibility) stays open: here objects are only faded or hidden on a copy.

## 1. What it is for

MatHud can build and compute, but it can't show *why* a result is true. In explanation mode the AI points at your drawing step by step: it fades what doesn't matter, adds arrows, labels, helper lines and measured angles, and says one or two sentences per step. It is also what the glasses will need, since they draw explanations over what you see.

**The rule everything follows:** it is easy to switch on and off, and switching it off gives back the canvas exactly as it was. The extra layer never changes the canvas or the program state.

**Decided by V (2026-12-24; the UX choices are in section 11):**

| Question | Choice |
|---|---|
| Best at, in the first version | Showing why a result is true. Replaying how a drawing was built and teaching with questions come later. |
| Words and buttons | A slim bar over the canvas |
| When it starts | When the user asks to be shown, or presses "Show me" under an answer. A plain "why" gets an answer in words. The AI never opens it on its own. |
| What remains after closing | A line in the chat with the steps' sentences folded under it, and a Replay link. The explanation itself is not saved with the workspace; when the drawing has changed, the explanation is made again for the canvas as it is now. |

## 2. How it feels

Example: a circle with diameter AB and a point C on it. The user asks "why is the angle at C 90°?", reads the short answer in the chat and presses Show me, or asks "show me why the angle at C is 90°" straight away. Step 3:

![Step 3: the circle is faded, the two smaller triangles are tinted and their equal angles marked, and a bar holds the sentence and the buttons](explanation_mode_step.png)

1. The rest of the drawing fades; the circle and AB stay bright; C gets a ring. *"AB is a diameter of the circle, and C is any other point on it."*
2. A dashed helper line OC appears, with the three equal lengths written by the app.
3. The two triangles are tinted and their equal angles marked α and β.
4. *"The angles of the big triangle add up to 180°, so 2α + 2β = 180°."*
5. *"So α + β, the angle at C, is 90°."* The app measures the angle and draws the square corner.

**The bar:** the sentence, then Back, Next, Play (part 5), clickable dots for the steps, Original, Close.
- It has one height for all steps of an explanation, at most a third of the canvas, so the view does not shift from step to step. On a narrow canvas the buttons become icons.
- Opening puts the keyboard focus on Next if the chat box is empty, so Enter and Space go on. Left and right arrows step; **Esc is Original**, the quickest way back. The keys work wherever the focus is, but not while somebody writes in a field. Space has no meaning of its own, since it presses the focused button.
- At the last step Next is disabled and Play starts again. Next during Play pauses it.
- A thin coloured frame around the canvas shows that the mode is on.

**On and off:**
- **Original** switches the explanation off at once and keeps its place. A small "Explanation, step 3 of 5" button stays at the bottom of the canvas to switch it back on. While it is off, the canvas works as always.
- **Close** removes it. The chat keeps "Explanation: Why the angle at C is 90° (5 steps)" with **Replay**, and unfolds into the sentences. Those words are saved with the chat; the marks and pictures are not. They need a place of their own in the chat transcript, since a saved tool call keeps only 80 characters of its arguments.
- If the drawing changes while the explanation is on (a tool in the next reply, undo, loading a workspace), it closes, so the change is visible, and a line in the chat says why.
- A command that only changes the view ("zoom in on C", `/fit`, `/polar`) switches to Original and keeps the step. Without this it would change the hidden canvas and seem to do nothing.
- If the drawing changes while it is switched off, nothing closes. Switching it back on then offers **Explain again**, unless undo has brought the same drawing back.
- Replay checks the drawing when pressed. If anything is different, slider values included, it asks the AI for a new explanation.

**The view:** the explanation has its own zoom and pan. It starts at the current view. When something in focus or marked would be off screen, under the bar or too small to see, it zooms to fit. Every step starts from that first view again, so a step looks the same whether it is reached with Next, Back or a dot. The real view does not move.

**While it is being made:** a model may need many seconds to write the steps, and the chat shows nothing in that time today. It shows "Preparing the explanation…". After two refused calls the AI answers in words and says that it couldn't be shown; the refusal text tells it so, since a chat turn has no limit on requests.

**Language:** the title, sentences and labels are in the language of the conversation, also after "Show me".

**Asking about a step:** the chat stays usable. The model is told which step is open, so "why are those equal?" is answered in the chat while the step stays open. A new explanation replaces the open one only when the user asks to be shown.

## 3. How it stays separate

**A stage above the canvas, showing a copy.** Opening an explanation copies the drawing's objects (`deepcopy` with one memo, as undo and `TrialFigure` do) and draws the copies in a stage of its own: a `div#explanation-stage` inside `#math-container`, above the canvas and the slider panel. The real canvas, still drawn, lies underneath. Switching off hides the div (`visibility`, since a renderer measures its parent and would find 0 under `display: none`); closing removes it.

    #explanation-stage (opaque white, z-index 22, above the slider panel's 20)
      back    Canvas2DRenderer: grid and faded objects; the element's opacity is about 0.2
      highlights  thick outlines of the objects that marks point out
      front   Canvas2DRenderer: objects in focus
      marks   arrows, labels, helper lines
      bar     sentence and buttons

- The stage has its own `CoordinateMapper` and grid objects, so zooming it does not touch the real view.
- `Canvas2DRenderer` takes its parent, a transparent background and a shared label layout as arguments.
- Pointer events stop at the stage. Opening ends a drag in progress; otherwise the canvas misses the mouse button coming up, and pans by itself after Close. While the stage is on, the covered slider panel is `inert`, so Tab and the arrow keys can't move a slider unseen. The stage shows the slider values in the same corner, as plain text: to change one, switch to Original.
- Each renderer moves overlapping point names apart by itself. With objects split over two layers the names would jump or collide, so the stage solves the layout once for both, and the texts of marks take part in it. An object that carries a mark counts as in focus; in the prototype the ringed point C had a faded, half-covered name.
- Fading is the opacity of a whole layer: no object gets a style or a `visible` flag. An object in focus brings the parts it is drawn through (`PARENT_ATTRIBUTES` in `drawable_dependency_manager.py`), and a part that two figures share is bright when either is in focus. The Roadmap's problem with shared sides disappears. A distribution or bar plot is linked to its curve, area and bars only by name (`managers/plot_kinds.py`), so those are added.
- Expressions read slider values from one global place, so the stage draws with the values from the moment it opened (`as_namespace` in `trial_figure.py` does this for paths).

**What the prototype showed** (headless Chrome with software drawing, so real screens are faster):

| Question | Result |
|---|---|
| Canvas, undo depth and view the same after stepping and closing? | Yes. The canvas's pixels are identical during, after, and after a redraw, in four scenes. |
| Cost of copying the objects | 7 to 21 ms |
| Drawing a step at an unchanged or slightly moved view | 35 to 100 ms for simple scenes, 220 to 590 ms for 40 segments or freshly sampled curves |
| Drawing after a big zoom | 0.3 to 1.1 s with curves and shaded inequalities |
| Drawing the marks | 0.3 to 5 ms |
| Switching off or on | under 1 ms |
| Does the copy look like the original? | At most 4 of 255 levels apart, from antialiasing |

Two consequences. Steps cross-fade; the zoom between steps is not animated, because a frame can take too long. Marks can be animated, because they are cheap.

**Why copies, and not the real objects:** curves keep their last plot on the object itself (`drawable._renderable`). A stage that drew the real curve replaced that plot with one made for the stage's view, and an implicit curve would then show the wrong piece during the next mouse-wheel zoom. Copies rule out this whole kind of mistake.

**When has the drawing changed?** The content is compared (objects and slider values, without zoom and pan) by `UndoRedoManager.drawing_signature()`, which leaves out datasets: they are stored among the drawables but never drawn, and plots do not follow their edits yet. So an edit in the Data tab closes nothing. Every visible change draws the canvas, so `ExplanationMode` listens to the draws and compares once, 150 ms after the first of them: a tool batch, undo, redo, load and clear need no call of their own. When a slider was already animated as the explanation opened, only the list of objects and their colours is compared until it stops; an animation that starts later closes the explanation, since somebody wants to see it move. Undo depth can't be used: during a chat turn it moves only at the end.

**Opening waits for the end of the tool batch.** Constructed points may only settle after a batch's last move, so a copy made in the middle could be wrong. A call to `show_explanation` with a later call in the same batch that changes the canvas is refused: draw first, explain last.

**Not touched:** the saved canvas state, undo, the name generator, the objects in the canvas text the model reads, and the vision snapshot (it reads the real canvas by its id). Two things are added outside the canvas: the title and sentences to the chat, which is saved with a workspace (PR 2), and one line naming the open step to the prompt's `<canvas>` block (PR 4).

## 4. The tool: `show_explanation(title, steps)`

One call, so small models can use it. The description asks for 3 to 5 steps that use known facts without proving them; up to 8 are accepted, for when the user wants more detail. The whole explanation is checked before anything opens. A refusal lists every problem at once.

| Step field | Meaning |
|---|---|
| `say` | One or two sentences. Shown, and later read aloud. No LaTeX; `x^2` and `sqrt(` become x² and √(. The model is told at most 160 characters; more than 220 are refused, since it can't count and a refusal costs seconds. |
| `formula` | LaTeX shown larger in the bar, or null. Refused when its braces don't match. Not read aloud. |
| `focus` | Names of objects that stay bright. Null: everything. |
| `hide` | Names of objects left out in this step, or null. A figure or a plot takes its sides, corners or bars along, unless something still shown needs them; an area, an angle or a segment leaves what it stands on. |
| `marks` | Extra visuals, at most 8, or null. |
| `check` | A statement the app tests on this drawing, or null (PR 3). |

A mark is `{type, at, text, color}`, all in one shape:

| `type` | `at` | Draws |
|---|---|---|
| `highlight` | object names or places | a thick coloured outline; a ring around a point or a place |
| `arrow` | one place, or from and to | an arrow, with `text` at its tail |
| `label` | one place | `text`; beside a dot when a line, a curve or a point is drawn there, so that it does not cover what it is about |
| `line` | two places | a dashed helper line |
| `area` | three or more places | a tinted polygon |
| `length` | two places | the segment and its measured length |
| `angle` | three places, the corner in the middle | the arc and its measured size, or a square corner at 90°, with thin lines along its sides where the drawing has none or a faded one |
| `curve` | one expression in x | a temporary curve (PR 3) |

- **An object's name** is read as `delete_object` reads it (BA for AB, BCDA for ABCD); the code is shared (`managers/object_names.py`). When a segment and a vector are both AB, both light up. A focus that would light nothing is refused.
- **A place** is a point's name (`C`) or coordinates: `(2, 3)`, and from PR 3 also ones that use the drawing, `(2, f(2))` or `(A.x, 0)`. The latter will be read by the same code as the maths tools (`expressions/canvas_names.py`).
- **Colours** are six names (blue, orange, green, red, purple, grey), picked to be readable on white.
- `text` on a `length` or `angle` names it (`α`, `r`). The app adds the number unless the text ends in `?`, which is how a step can hold back the answer. A number that the text gives itself has to be the measured one, rounded; otherwise the call is refused. Where the value behind it would be false, a text is shown as written: with a power (`a² = 9` is right on a side of 3), for anything that is not a plain name (`tan α = 3/4`, `α + β`, `OP > r`), and for a quantity that is negative there (`Δy = -2`).
- Shading "the area under the curve" needs a coloured area that is already on the canvas; no mark does it.
- An `x-axis`, a `grid`, a slider or a dataset in `focus` or `hide` is left out without a word: they are no objects of the drawing, but models name them.
- Marks last for their own step only.

**Numbers come from the app.** Measured marks are computed. From PR 3, `{f(2)}` in `say` and `text` is replaced by its value, and `length(A, B)`, `angle(A, C, B)` in degrees and `area(ABC)` can be used there and in `check`. An angle inside sin, cos or tan is refused, since those take radians.

**`check`** is an equation or inequality such as `length(A, O) = length(O, C)`. It uses the tolerance of `inspect_relation`. If it is false on this drawing, the call is refused with both values, so the AI can't explain something the drawing contradicts. If it holds, the bar shows "✓ true in this drawing". That is a check of this one drawing, not a proof, and the wording says so.

**The result** gives the number of steps, the measured values and, from PR 3, the checks. It asks for a reply of one short sentence, since the steps are in the chat already. A second refusal in one turn tells the model to answer in words.

**Wiring:** `META_TOOLS` in `tool_kinds.py`, since it neither changes the canvas nor computes a value; `_NON_REPLAYABLE_FUNCTIONS` in the action traces; `DISPLAY_TEXT_ARGUMENTS` for its texts. The result's key repeats every argument today, which would send all steps back to the model, so it is shortened. The server only logs invalid arguments and Anthropic gets no `strict`, so `explanation.py` enforces every limit itself.

**Told to the model** in the tool's description: use it only when the user asks to be shown or walked through ("show me why", "walk me through it", "explain it on the canvas"). Answer a plain "why" or "explain" in words, and do not open an explanation for it: the user has a Show me button. Never create real objects to explain; use marks. Until `curve` arrives in PR 3, an empty canvas is refused.

## 5. Starting it: asking and "Show me"

- **Only wording that asks to be shown** opens it: "show me why", "walk me through it", "explain it on the canvas". These lead to the tool through tool search (`tool_search/intents/`). "Show me the graph of x^2" and the like keep leading to the drawing tools. A plain "why is this angle 90°?" is answered in words, with the Show me button below.
- **Nothing opens unasked.** Once found, a tool stays loaded for the whole conversation, so a model could use it on any later question. The trial in PR 2 includes ten plain requests and ten plain "why" questions that must not open it. Haiku passed it (section 8). If another model fails it, a call nobody asked for should show a link in the chat instead of opening.
- **Show me** is a small button under the latest AI answer, when the canvas has objects. It sends a visible message, "Show me this on the canvas, step by step". The request carries a flag, and the server loads the tool in `start_turn` (`server/routes/message_turn.py`) for every kind of provider, which saves a search round.
- **Explain again** uses the same path with the title.
- **The open step** goes into the `<canvas>` block of the prompt as one line. That needs a new field in `server/conversation/user_message.py`, which drops fields it does not know.
- Replay lives as long as the chat on the page. It does not come back with a loaded workspace.

## 6. Play and reading aloud

While the speaker is on, every step is read aloud, also when the user presses Next; while it is off, nothing ever speaks. The speaker starts off. Play moves on by itself: after the sentence has been read aloud, or after a reading time (60 ms per character, at least 2.5 s). A speaker button in the bar turns the voice on or off, is remembered, and is only there when Kokoro is installed (`/api/tts/voices` says so). Kokoro is loaded for American English only, so explanations in other languages have no voice, and the speaker button says why. The first request can take minutes while the voice loads: it is loaded when the speaker is turned on, and without sound after 3 seconds Play continues at reading pace. The player has its own `TTSController`, because the existing one has a single listener that the chat menu uses. Fetching is split from playing, so the next sentence can load early, and requests are numbered, because `stop()` does not cancel one on its way and an old sentence could play after Next.

## 7. Code

`static/client/explanation/`, with the parts that must carry over to other platforms free of browser code:

| File | Does | Browser? |
|---|---|---|
| `explanation.py` | `Explanation`, `Step`, `Mark`; reads the tool's input and its limits | no |
| `drawing_check.py` | whether its names and places are on this drawing | no |
| `places.py`, `measured_text.py` | names and places to coordinates; what a length or an angle shows (PR 3: `{...}`, `check`) | no |
| `scene_copy.py` | the copies, slider values, parts of what is in focus | no |
| `view_fit.py` | whether a step's view shows what it is about, and the view that does | no |
| `drawing_watch.py` | whether the drawing or its view has changed | no |
| `player.py` | current step, on, off, play; clock injected | no |
| `mark_shapes.py` | marks to math shapes with their measured texts | no |
| `mark_layout.py`, `drawn_places.py` | marks in pixels, and where their texts go | no |
| `stage.py` | the layers, own view, fitting around the bar, resize | yes |
| `mark_painter.py` | draws marks and outlines through the Canvas2D adapter | yes |
| `stage_pointer.py`, `explanation_keys.py` | wheel, drag and pinch on the stage; the keys | yes |
| `explanation_mode.py` | opens, steps, switches off and on, closes; gives way to changes of the canvas | yes |
| `explanation_bar.py` | the bar and the "switch back on" button | yes |

Outside the folder: `managers/object_names.py` finds the object a name means, `tools/explanation_tool.py` handles the calls and opens the explanation at the end of its batch, `chat/explanation_entry.py` builds what stays in the chat, `server/tool_definitions/explanation.py` holds the schema and `server/tool_search/intents/explanation.py` decides which wording finds it.

On the fallback SVG renderer the tool answers that explanations need Canvas2D. `redrawMatHudCanvas` in `main.py` also tells the stage about a new size.

## 8. Plan: five pull requests

Each is reviewed by a fresh agent, tested in both suites and merged on its own.

1. **The stage** (built). Copy, layers, focus and hide, own view, on and off, noticing a changed drawing. No tool yet, only a test hook. *Done when* state, undo and redo depth, view, browser backup, next generated name and canvas pixels are the same before opening, while open, switched off and closed. The test scenes are the saved-workspace fixtures plus loci, implicit curves, every data plot, sliders and the polar grid; with a drag in progress, a resize while switched off, and a mouse-wheel zoom right after closing. `resetMatHudSession` closes the stage.
2. **The tool and the bar** (built). `show_explanation` with focus, hide and every mark except `curve` (`length` and `angle` already show their measured sizes); places are point names or plain numbers; the bar with Back, Next, the step dots, Original, Close; mouse wheel and drag inside the stage; the title line with the folded sentences and Replay in the chat (until PR 4, Replay and switching back on only say when the drawing has changed, and to ask again); the Show me button; "Preparing the explanation…"; tool search. *Done when* the user can ask "show me why", or press Show me under an answer, on the PC and step through the explanation. Show me belongs here because a plain "why" depends on it. **V tries it here**, before the rest is built.
3. **Checked numbers.** `check`; `{...}` and the functions `length()`, `angle()` and `area()` in texts; computed places such as `(2, f(2))`; and `curve`, which allows explaining on an empty canvas.
4. **Chat side.** Explain again by button, and the open step in the prompt. The Data tab changed the same prompt and chat column, so read its code first.
5. **Play.** Timed steps, reading aloud, marks that draw themselves in.

**Trying it with real models** belongs to PR 2: ten "show me why" requests (geometry, tangent and slope, roots, a shaded area, a fit), and ten plain requests and ten plain "why" questions that must not open it, with a small cloud model (Haiku). Looked at: is the call accepted within two tries, does each step point at the right thing, is the reasoning right. Recorded calls join the scenario suite, which also checks that the canvas state did not change.

**What the trial showed** (Claude Haiku 5.5, 2026-12-24, one run of each): all ten requests to be shown something opened an explanation, with 3 to 5 steps, right reasoning and marks at the right things; none of the other twenty did. It took 5 to 12 seconds. Two of twelve calls were refused and corrected at once: a highlight at coordinates and an axis in `focus`, which are both accepted now. Also changed after it: thin sides for angles, labels beside what they are about, typed powers, and an answer of one sentence that no longer retells the steps. A second run of the ten requests passed too, with nine of the ten answers that short. The ten prompts are the scenarios EX-01 to EX-10; the reference calls there were written by hand.

**Tool search** has broken before when tools were added: compare about 1,000 mixed queries with main before each push, above all those with "why", "show" and "explain" that belong to other tools ("run a topological sort and explain the ordering").

## 9. Later, once this has been used

- Replay how a drawing was built, with the same bar.
- Questions: a step that waits for the user's answer.
- Moving steps, such as a secant turning into a tangent: a slider moves in the copy only.
- "Keep this": turn a helper line into a real object, as one undo step.

## 10. Risks

- **Wrong explanations.** Measured marks and `check` catch false statements about the drawing, not faulty reasoning. The test with real models decides whether small models need more help, such as fewer mark types.
- **Memory.** Three more canvases of the full size while an explanation is open. They are freed on Close.
- **A slider animation running underneath** goes on, unseen, and uses time. The stage shows the values from when it opened.

## 11. UX choices, decided by V (2026-12-24)

| Question | Answer |
|---|---|
| Sliders while it is on (PR 1) | values shown, locked |
| What the chat keeps in words (PR 2) | the steps, folded under the title line; saved with the chat like any text |
| Which questions open it (PR 2) | only wording that asks to be shown; a plain "why" is answered in words with the Show me button |
| Where the answer to a question about a step goes (PR 2, PR 4) | in the chat, the step stays open; a new explanation only when asked to be shown |
| Zooming by itself (PR 1) | only when something would be hidden or tiny |
| How detailed (PR 2) | short, 3 to 5 steps |
| When it speaks (PR 5) | every step while the speaker is on, also when pressing Next; never while it is off, and it starts off. To be tried in use |

Not asked, defaults taken: Show me only under the latest finished answer and not beside a Replay; only checked steps carry a note; a reloaded chat keeps the title and the folded sentences, without Replay.
