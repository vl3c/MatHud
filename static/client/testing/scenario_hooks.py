"""
Browser hooks for the agentic scenario-testing harness.

The harness (``cli/scenarios/``) drives the real app in headless Chrome and talks
to it only through these ``window`` functions. Like ``getMatHudTestResults`` they
take and return JSON strings:

    getMatHudCanvasState(optionsJson?)   canvas state, optionally with an inspection view
    runMatHudToolCalls(callsJson, optionsJson?)  run one tool batch exactly as a model batch runs
    resetMatHudSession(optionsJson?)     clear canvas, undo history, traces, metrics and chat
    getMatHudTurnStatus()                whether a chat turn is running, and its progress
    sendMatHudMessage(text, modelId?, optionsJson?)  send a chat message as the user (live mode)
    stopMatHudTurn()                     stop the running chat turn
    fitMatHudView(optionsJson?)          zoom the view to fit every drawable (automation display only)
    setMatHudAutomationGuards(optionsJson)  refuse workspace tools while an automated run drives the window
    matHudExplanation(commandJson?)      open, step through, switch off or on, or close an explanation

``fitMatHudView`` is for the automation paths only (the CLI's attach mode,
``desktop prompt`` and ``desktop fit``): in regular use the app never pans or
zooms on its own, so no UI or AI-turn code path calls it.

See documentation/development/agentic_scenario_testing.md.

The helpers below the hook class are plain Python over the canvas objects, so the
Brython test runner can exercise them without a browser session.
"""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from browser import ajax, document, window

from explanation.explanation import Explanation, Step
from view.content_extent import (
    FIT_MIN_HALF_SPAN,
    FIT_PADDING,
    FUNCTION_CLASSES,
    POLYGON_CLASSES,
    TRACED_CLASSES,
    content_extent,
    fit_window,
    polygon_vertices,
    safe_eval,
    safe_eval_pair,
)
from workspace.saved_notation import with_notation

if TYPE_CHECKING:
    from chat.ai_interface import AIInterface
    from explanation.explanation_mode import ExplanationMode
    from view.canvas import Canvas

# Step used to probe listed vertical asymptotes: f(a - h) and f(a + h), h = 1e-7 * max(1, |a|).
ASYMPTOTE_PROBE_STEP = 1e-7
# ...and the step of the far probes, so slow growth shows: ln|x| is -16.1 at 1e-7 from 0, -9.2 at 1e-4
ASYMPTOTE_FAR_PROBE_STEP = 1e-4
# Tools that read or write the server's workspace directory: an attached automated run
# (the CLI driving someone's desktop window) refuses them, since that directory is the user's.
WORKSPACE_TOOLS = ("save_workspace", "load_workspace", "list_workspaces", "delete_workspace")
WORKSPACE_TOOLS_BLOCKED_MESSAGE = (
    "Error: workspace tools are blocked by an automated run driving this window from the MatHud CLI "
    "(they would use your own workspace directory). The block lifts by itself about {lease:.0f} s after "
    "the run stops renewing it; reload the window to lift it now."
)
# The block is a lease: it lapses unless the CLI renews it, so a CLI that crashed or was
# killed cannot leave the window refusing workspace tools.
DEFAULT_GUARD_LEASE_S = 90.0
MAX_GUARD_LEASE_S = 600.0


class WorkspaceToolsBlock:
    """Swaps the workspace tools in ``functions`` for a refusal until a lease runs out.

    The refusal checks the lease when called: once it has lapsed, the real tools
    are put back and the call goes through to them, so no timer is needed.
    """

    def __init__(self, functions: Dict[str, Any], clock: Callable[[], float] = time.time) -> None:
        self.functions = functions
        self.clock = clock
        self.set_aside: Dict[str, Any] = {}
        self.expires_at = 0.0
        self.lease_s = DEFAULT_GUARD_LEASE_S

    @property
    def active(self) -> bool:
        """True while blocked; a lapsed lease is lifted here."""
        if self.set_aside and self.clock() >= self.expires_at:
            self.lift()
        return bool(self.set_aside)

    def block(self, lease_s: float = DEFAULT_GUARD_LEASE_S) -> None:
        """Block (or renew the block) for ``lease_s`` seconds from now."""
        self.lease_s = min(max(float(lease_s), 1.0), MAX_GUARD_LEASE_S)
        self.expires_at = self.clock() + self.lease_s
        for name in WORKSPACE_TOOLS:
            if name in self.functions and name not in self.set_aside:
                self.set_aside[name] = self.functions[name]
                self.functions[name] = self._refusal(name)

    def lift(self) -> None:
        for name, function in list(self.set_aside.items()):
            self.functions[name] = function
            del self.set_aside[name]

    def remaining_s(self) -> float:
        return max(self.expires_at - self.clock(), 0.0) if self.active else 0.0

    def _refusal(self, name: str) -> Callable[..., Any]:
        def refuse(*args: Any, **kwargs: Any) -> Any:
            if not self.active:  # the lease lapsed: the real tool is back, so run it
                return self.functions[name](*args, **kwargs)
            return WORKSPACE_TOOLS_BLOCKED_MESSAGE.format(lease=self.lease_s)

        return refuse


class ScenarioHooks:
    """Registers the scenario-testing hooks on ``window`` for one AIInterface."""

    def __init__(self, ai_interface: "AIInterface", explanation_mode: Optional["ExplanationMode"] = None) -> None:
        self.ai = ai_interface
        self.explanation_mode = explanation_mode
        # Created on first use: the AI interface's function table is set up after the hooks.
        self._workspace_block: Optional[WorkspaceToolsBlock] = None

    @property
    def canvas(self) -> "Canvas":
        return self.ai.canvas

    def register(self) -> None:
        """Expose the hooks on ``window``."""
        window.getMatHudCanvasState = self.get_canvas_state
        window.runMatHudToolCalls = self.run_tool_calls
        window.resetMatHudSession = self.reset_session
        window.getMatHudTurnStatus = self.get_turn_status
        window.sendMatHudMessage = self.send_message
        window.stopMatHudTurn = self.stop_turn
        window.fitMatHudView = self.fit_view
        window.setMatHudAutomationGuards = self.set_automation_guards
        window.matHudExplanation = self.run_explanation

    # ------------------------------------------------------------------
    # Hooks
    # ------------------------------------------------------------------

    def get_canvas_state(self, options_json: Any = None) -> str:
        """``{"state": ..., "inspection": ...?}``.

        Options: ``inspect`` (bool) adds the inspection view; ``samples``
        (``{function_name or "*": [x, ...]}``) and ``t_samples`` (the same for
        parametric curves) add function values to it.
        """
        try:
            options = parse_options(options_json)
            payload: Dict[str, Any] = {"state": with_notation(self.canvas.get_canvas_state())}
            if options.get("inspect"):
                payload["inspection"] = build_inspection(self.canvas, options.get("samples"), options.get("t_samples"))
            return to_json(payload)
        except Exception as exc:
            return to_json({"status": "error", "error": str(exc)})

    def run_tool_calls(self, calls_json: Any, options_json: Any = None) -> str:
        """Run one batch through ``AIInterface.execute_tool_batch``, the model's batch path.

        Returns the traced calls, the state after the batch, the undo and redo
        depths before and after, and which calls are undoable. Refused with
        ``{"status": "busy"}`` while a chat turn runs, so scripted calls never
        mix into a user turn's canvas or metrics.

        By default the batch is one undo step, as a one-batch reply is. Option
        ``turn`` replays a reply of several batches as a chat turn runs it, in one
        undo group: ``"continue"`` runs the batch in the turn's group (opening it)
        and leaves the group open; ``"end"`` runs it in the group and then closes
        it, adding one entry if the turn changed the canvas. A batch without the
        option first closes a group a previous call left open.
        """
        try:
            calls = normalize_tool_calls(json.loads(str(calls_json)))
            turn = parse_options(options_json).get("turn")
            if turn not in (None, "continue", "end"):
                raise ValueError(f"turn must be 'continue' or 'end', got {turn!r}")
        except Exception as exc:
            return to_json({"status": "error", "error": f"Invalid tool calls: {exc}"})
        if self.ai.is_processing or self.ai._turn_metrics.is_active:
            return to_json({"status": "busy", "error": "a chat turn is running"})
        if turn is None:
            self.ai._close_turn_undo_group()
        undo_before, redo_before = undo_depths(self.canvas)
        if turn is not None:
            self.ai._open_turn_undo_group()
        try:
            try:
                batch = self.ai.execute_tool_batch(calls, None)
            finally:
                if turn == "end":
                    self.ai._close_turn_undo_group()
        except Exception as exc:
            undo_after, redo_after = undo_depths(self.canvas)
            return to_json(
                {
                    "status": "error",
                    "error": str(exc),
                    "undo_depth_before": undo_before,
                    "undo_depth_after": undo_after,
                    "redo_depth_before": redo_before,
                    "redo_depth_after": redo_after,
                }
            )
        undo_after, redo_after = undo_depths(self.canvas)
        undoable = set(self.ai.undoable_functions)
        return to_json(
            {
                "status": "ok",
                "traced": batch["traced_calls"],
                "undoable": [call["function_name"] in undoable for call in calls],
                "state": batch["state_after"],
                "trace_id": (batch["trace"] or {}).get("trace_id"),
                "undo_depth_before": undo_before,
                "undo_depth_after": undo_after,
                "redo_depth_before": redo_before,
                "redo_depth_after": redo_after,
            }
        )

    def reset_session(self, options_json: Any = None) -> str:
        """Clear everything a scenario could have left behind, without saving a workspace.

        Options: ``fixture`` (a workspace-shaped canvas state, or ``{"state": ...}``)
        is restored after the reset; ``conversation`` (bool, default false) also
        POSTs ``/new_conversation`` to reset the server's chat history (each POST
        starts a new server session log); ``chat`` (bool, default true) clears the
        chat panel.
        """
        try:
            options = parse_options(options_json)
            if self.ai.is_processing:
                self.ai.stop_ai_processing()
            # A turn group a replayed reply left open must not survive into the next scenario.
            self.ai._close_turn_undo_group()
            if self.explanation_mode is not None:
                self.explanation_mode.close()
            reset_canvas_session(self.canvas)
            fixture = options.get("fixture")
            if isinstance(fixture, dict):
                state = fixture.get("state", fixture)
                self.ai.workspace_manager.restore_canvas_state(state)
                clear_undo_history(self.canvas)
            self.ai._trace_collector.clear()
            self.ai._turn_metrics.clear()
            if options.get("chat", True):
                # clear_chat also forgets the saved-chat transcript and the typeset math.
                self.ai._chat_ui.clear_chat()
            if options.get("conversation"):
                req = ajax.ajax()
                req.open("POST", "/new_conversation", True)
                req.set_header("content-type", "application/json")
                req.send()
            return to_json({"status": "ok", "fixture": isinstance(fixture, dict)})
        except Exception as exc:
            return to_json({"status": "error", "error": str(exc)})

    def get_turn_status(self) -> str:
        """``{"processing", "completed_turns", "last_outcome", "tool_batches", "requests", "tool_calls"}``."""
        try:
            return to_json(turn_status(bool(self.ai.is_processing), self.ai._turn_metrics))
        except Exception as exc:
            return to_json({"status": "error", "error": str(exc)})

    def send_message(self, text: Any, model_id: Any = None, options_json: Any = None) -> str:
        """Send ``text`` as the user; ``modelId`` selects an existing model option first.

        Vision is switched off for this request, so it does not depend on a canvas
        capture, and the user's toggle is restored once the request is built.
        Options: ``max_requests`` caps the turn's model requests (the turn ends
        instead of sending more); ``response_timeout_ms`` replaces the client's
        response timeouts for this turn (a local model may think longer than 60 s).
        Refused while images are attached in the chat input, so they are not sent
        with the automated prompt. The selector's previous choice is restored once
        the request is built (the turn keeps the model it started with).
        """
        try:
            if self.ai.is_processing:
                return to_json({"status": "busy"})
            if pending_images(self.ai):
                return to_json(
                    {"status": "error", "error": "images are attached in the chat input; remove them first"}
                )
            options = parse_options(options_json)
            request_limit = _positive_int(options.get("max_requests"))
            timeout_ms = _positive_int(options.get("response_timeout_ms"))
            selector = document["ai-model-selector"] if model_id else None
            previous_model: Optional[str] = None
            if selector is not None:
                values = [str(option.value) for option in selector.options]
                if str(model_id) not in values:
                    return to_json({"status": "error", "error": f"Model option not found: {model_id}"})
                # Put back only a choice the list still offers (a placeholder would blank the dropdown).
                previous_model = str(selector.value) if str(selector.value) in values and selector.value else None
                selector.value = str(model_id)
            toggle = document["vision-toggle"] if "vision-toggle" in document else None
            vision_was_on = bool(toggle.checked) if toggle is not None else False
            if toggle is not None:
                toggle.checked = False
            try:
                # The prompt (including use_vision and the turn's model) is built synchronously inside this call.
                self.ai.send_user_message(str(text), request_limit, timeout_ms)
            finally:
                if toggle is not None:
                    toggle.checked = vision_was_on
                if selector is not None and previous_model is not None:
                    selector.value = previous_model
            return to_json({"status": "started"})
        except Exception as exc:
            return to_json({"status": "error", "error": str(exc)})

    def set_automation_guards(self, options_json: Any = None) -> str:
        """Option ``block_workspace_tools`` (bool): refuse the workspace tools, or allow them again.

        A blocked tool answers with an error result instead of reading or writing
        the server's workspace directory. The block is a lease of ``lease_s``
        seconds (default 90): the CLI renews it while it drives someone's desktop
        window and lifts it when its run ends; if the CLI dies, it lapses by
        itself. A page reload also lifts it.
        """
        try:
            options = parse_options(options_json)
            block = self._workspace_block
            if block is None or block.functions is not self.ai.available_functions:
                block = self._workspace_block = WorkspaceToolsBlock(self.ai.available_functions)
            if options.get("block_workspace_tools") is True:
                block.block(float(options.get("lease_s") or DEFAULT_GUARD_LEASE_S))
            elif options.get("block_workspace_tools") is False:
                block.lift()
            return to_json(
                {
                    "status": "ok",
                    "workspace_tools_blocked": block.active,
                    "expires_in_s": round(block.remaining_s(), 1),
                }
            )
        except Exception as exc:
            return to_json({"status": "error", "error": str(exc)})

    def stop_turn(self) -> str:
        """Stop the running chat turn, if any."""
        try:
            if not self.ai.is_processing:
                return to_json({"status": "idle"})
            self.ai.stop_ai_processing()
            return to_json({"status": "stopped"})
        except Exception as exc:
            return to_json({"status": "error", "error": str(exc)})

    def fit_view(self, options_json: Any = None) -> str:
        """Zoom the view so every drawable fills it, for someone watching an automated run.

        Presentation only, like a mouse zoom: no undo entry, the redo stack and the
        drawables stay as they are, and the coordinate mode is kept. With nothing
        to fit the view is left alone. Refused (``busy``) while a chat turn runs.
        Options: ``padding`` (share of the span on each side, default 0.12) and
        ``min_half_span`` (default 1). Only the automation paths call this hook.
        """
        try:
            if self.ai.is_processing:
                return to_json({"status": "busy", "error": "a chat turn is running"})
            options = parse_options(options_json)
            padding = float(options.get("padding", FIT_PADDING))
            min_half_span = float(options.get("min_half_span", FIT_MIN_HALF_SPAN))
            extent = content_extent(self.canvas)
            if extent is None:
                return to_json({"status": "ok", "fitted": False, "reason": "nothing to fit"})
            center_x, center_y, range_val, axis = fit_window(
                extent, float(self.canvas.width), float(self.canvas.height), padding, min_half_span
            )
            self.canvas.zoom(center_x, center_y, range_val, axis)
            return to_json(
                {
                    "status": "ok",
                    "fitted": True,
                    "extent": extent,
                    "view": self.canvas.get_canvas_state().get("Cartesian_System_Visibility"),
                }
            )
        except Exception as exc:
            return to_json({"status": "error", "error": str(exc)})

    def run_explanation(self, command_json: Any = None) -> str:
        """Drive the explanation mode, and say how it stands.

        Commands: ``{"open": {"title", "steps": [{"focus", "hide"}, ...]}}``, ``{"go_to": index}``,
        ``{"switch": "off" or "on"}``, ``{"close": true}``; ``{}`` only asks. Returns
        ``{"open", "on", "step", "steps", "closed_because"}``.
        """
        try:
            if self.explanation_mode is None:
                raise ValueError("this page has no explanation mode")
            run_explanation_command(self.explanation_mode, parse_options(command_json))
            return to_json({"status": "ok", **explanation_status(self.explanation_mode)})
        except Exception as exc:
            return to_json({"status": "error", "error": str(exc)})


# ----------------------------------------------------------------------
# Plain helpers (tested by client_tests/test_scenario_hooks.py)
# ----------------------------------------------------------------------


def to_json(data: Any) -> str:
    """Serialize hook output; values JSON cannot express become strings."""
    return json.dumps(data, default=str)


def parse_options(raw: Any) -> Dict[str, Any]:
    """Parse an optional JSON options argument; missing or empty means ``{}``."""
    if raw is None:
        return {}
    text = str(raw).strip()
    if not text or text in ("undefined", "null"):
        return {}
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("options must be a JSON object")
    return parsed


def normalize_tool_calls(raw_calls: Any) -> List[Dict[str, Any]]:
    """Accept ``[{"function_name", "arguments"}]`` or the scenario form ``[{"tool", "args"}]``."""
    if not isinstance(raw_calls, list):
        raise ValueError("calls must be a JSON list")
    calls: List[Dict[str, Any]] = []
    for raw in raw_calls:
        if not isinstance(raw, dict):
            raise ValueError("each call must be a JSON object")
        name = raw.get("function_name", raw.get("tool"))
        arguments = raw.get("arguments", raw.get("args", {}))
        if not isinstance(name, str) or not name:
            raise ValueError("each call needs a function_name")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise ValueError(f"arguments of {name} must be a JSON object")
        call: Dict[str, Any] = {"function_name": name, "arguments": arguments}
        if raw.get("id") is not None:
            call["id"] = raw["id"]
        calls.append(call)
    return calls


def _positive_int(value: Any) -> Optional[int]:
    """``value`` as a positive int, or None (absent, not a number or not positive)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        return None
    return int(value)


def run_explanation_command(mode: "ExplanationMode", command: Dict[str, Any]) -> None:
    """Run one command of ``matHudExplanation``."""
    if "open" in command:
        raw = command["open"]
        steps = tuple(
            Step(None if step.get("focus") is None else tuple(step["focus"]), tuple(step.get("hide") or ()))
            for step in raw["steps"]
        )
        mode.open(Explanation(str(raw.get("title", "")), steps))
    if "go_to" in command:
        mode.go_to(int(command["go_to"]))
    if command.get("switch") == "off":
        mode.switch_off()
    elif command.get("switch") == "on":
        mode.switch_on()
    if command.get("close"):
        mode.close()


def explanation_status(mode: "ExplanationMode") -> Dict[str, Any]:
    """Whether an explanation is open and on, and at which step, counted from 0."""
    player = mode.player
    return {
        "open": player is not None,
        "on": mode.is_on,
        "step": None if player is None else player.index,
        "steps": 0 if player is None else player.count,
        "closed_because": mode.closed_because,
    }


def undo_depths(canvas: "Canvas") -> tuple[int, int]:
    """Current undo and redo stack sizes."""
    manager = canvas.undo_redo_manager
    return len(manager.undo_stack), len(manager.redo_stack)


def clear_undo_history(canvas: "Canvas") -> None:
    """Empty the undo and redo stacks."""
    manager = canvas.undo_redo_manager
    manager.undo_stack = []
    manager.redo_stack = []


def reset_canvas_session(canvas: "Canvas") -> None:
    """Return the canvas to its start-up state without archiving anything.

    Drawables, computations, name-generator state, view, coordinate system
    (cartesian), grid visibility and the undo and redo stacks are all reset.
    """
    canvas.drawable_manager.drawables.clear()
    canvas._reset_name_generator_state()
    canvas.computations = []
    manager = canvas.coordinate_system_manager
    manager.set_mode("cartesian", redraw=False)
    manager.cartesian_grid.visible = True
    manager.polar_grid.visible = True
    clear_undo_history(canvas)
    canvas.reset()


def turn_status(is_processing: bool, collector: Any) -> Dict[str, Any]:
    """Summarize the chat turn state from the turn-metrics collector."""
    last = collector.last_turn()
    progress = collector.progress()
    return {
        "processing": is_processing,
        "completed_turns": collector.completed_turns,
        "last_outcome": last.get("outcome") if isinstance(last, dict) else None,
        "requests": progress["requests"],
        "tool_batches": progress["tool_batches"],
        "tool_calls": progress["tool_calls"],
    }


def build_inspection(
    canvas: "Canvas",
    samples: Optional[Dict[str, Any]] = None,
    t_samples: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Attributes the canvas state omits, for checks and invariants.

    Per drawable: class, name, colour, attached label, and derived values
    (angle degrees, polygon vertices in order). Globally: undo and redo
    depths, grid visibility, the coordinate-system mode and the point-name
    generator's hints. Functions get the requested samples and a probe of
    every listed vertical asymptote.
    """
    undo_depth, redo_depth = undo_depths(canvas)
    manager = canvas.coordinate_system_manager
    drawables = [describe_drawable(drawable, samples or {}, t_samples or {}) for drawable in canvas.get_drawables()]
    return {
        "drawables": drawables,
        "undo_depth": undo_depth,
        "redo_depth": redo_depth,
        "coordinate_mode": str(manager.mode),
        "grid_visible": {
            "cartesian": bool(getattr(manager.cartesian_grid, "visible", False)),
            "polar": bool(getattr(manager.polar_grid, "visible", False)),
            "active": bool(manager.is_grid_visible()),
        },
        "polar_radial_spacing": _plain(getattr(manager.polar_grid, "_current_radial_spacing", None)),
        "name_hints": _name_hints(canvas),
    }


def describe_drawable(drawable: Any, samples: Dict[str, Any], t_samples: Dict[str, Any]) -> Dict[str, Any]:
    """Inspection record for one drawable."""
    class_name = str(drawable.get_class_name())
    info: Dict[str, Any] = {
        "class": class_name,
        "name": str(getattr(drawable, "name", "")),
        "color": _plain(getattr(drawable, "color", None)),
    }
    label = _attached_label(drawable)
    if label is not None:
        info["label"] = {
            "text": str(getattr(label, "text", "") or ""),
            "visible": bool(getattr(label, "visible", False)),
        }
    if class_name == "Angle":
        info.update(_angle_details(drawable))
    elif class_name in POLYGON_CLASSES:
        info["vertices"] = polygon_vertices(drawable)
    elif class_name in FUNCTION_CLASSES:
        xs = _requested_values(samples, info["name"])
        if xs:
            info["samples"] = [[x, safe_eval(drawable.function, x)] for x in xs]
        probes = _asymptote_probes(drawable)
        if probes:
            info["asymptote_probes"] = probes
    elif class_name in TRACED_CLASSES:
        # A polar curve's samples are θ values; the points are (r cos θ, r sin θ)
        ts = _requested_values(t_samples, info["name"])
        if ts:
            info["t_samples"] = [[t] + safe_eval_pair(drawable.evaluate, t) for t in ts]
    return info


def _attached_label(drawable: Any) -> Any:
    label = getattr(drawable, "label", None)
    if label is None:
        segment = getattr(drawable, "segment", None)
        label = getattr(segment, "label", None) if segment is not None else None
    if label is None or not hasattr(label, "text"):
        return None
    return label


def _angle_details(angle: Any) -> Dict[str, Any]:
    details: Dict[str, Any] = {
        "angle_degrees": _plain(getattr(angle, "angle_degrees", None)),
        "raw_angle_degrees": _plain(getattr(angle, "raw_angle_degrees", None)),
        "is_reflex": bool(getattr(angle, "is_reflex", False)),
    }
    for key in ("vertex_point", "arm1_point", "arm2_point"):
        point = getattr(angle, key, None)
        details[key.replace("_point", "")] = [point.x, point.y] if point is not None else None
    return details


def _requested_values(requests: Dict[str, Any], name: str) -> List[float]:
    values: List[float] = []
    for key in (name, "*"):
        entry = requests.get(key)
        if isinstance(entry, list):
            values.extend(float(value) for value in entry if isinstance(value, (int, float)))
    return values


def _asymptote_probes(function: Any) -> List[List[Any]]:
    probes: List[List[Any]] = []
    for asymptote in getattr(function, "vertical_asymptotes", None) or []:
        try:
            a = float(asymptote)
        except (TypeError, ValueError):
            continue
        h = ASYMPTOTE_PROBE_STEP * max(1.0, abs(a))
        far = ASYMPTOTE_FAR_PROBE_STEP * max(1.0, abs(a))
        values = [safe_eval(function.function, x) for x in (a - h, a + h, a - far, a + far)]
        probes.append([a] + values)
    return probes


def pending_images(ai: Any) -> int:
    """How many images are attached in the chat input (they would go out with the next message)."""
    attachment = getattr(ai, "_image_attachment", None)
    try:
        return len(attachment.images) if attachment is not None else 0
    except Exception:
        return 0


def _name_hints(canvas: "Canvas") -> Dict[str, Any]:
    try:
        generator = canvas.drawable_manager.name_generator.point_generator
        return {str(key): dict(value) for key, value in generator.used_letters_from_names.items()}
    except Exception:
        return {}


def _plain(value: Any) -> Any:
    """Keep JSON scalars (NaN and infinity stay floats), stringify anything else."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)
