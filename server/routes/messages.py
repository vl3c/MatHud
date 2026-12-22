"""The two chat routes: a prompt in, the model's reply out, streamed or in one piece."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, cast

from flask import Response, request, stream_with_context
from flask.typing import ResponseReturnValue

from server.app_manager import AppManager, JsonValue, MatHudFlask
from server.routes.auth import require_auth
from server.routes.message_request import InvalidMessageRequest, read_message_request
from server.routes.message_turn import MessageTurn, start_turn
from server.routes.reply_stream import ABANDONED_FINAL_EVENT, ReplyStream, event_line
from server.routes.responses import error_response
from server.tool_call_processor import ToolCallProcessor

EVENT_STREAM_MIMETYPE = "application/x-ndjson"


def register(app: MatHudFlask) -> None:
    @app.route("/send_message_stream", methods=["POST"])
    @require_auth
    def send_message_stream() -> ResponseReturnValue:
        """Stream AI response tokens for the provided message payload.

        Routes to appropriate API based on model type:
        - OpenAI reasoning models (GPT-6, GPT-5.6): Uses Responses API with reasoning streaming
        - Other models (OpenRouter, Anthropic, local): Use their provider's chat streaming

        Returns a newline-delimited JSON stream with events of shape:
        {"type":"reasoning","text":"..."}\\n for reasoning tokens (reasoning models only)
        {"type":"activity"}\\n now and then while the model writes reasoning or tool calls that are not shown
        {"type":"token","text":"..."}\\n for incremental response tokens
        {"type":"final","ai_message":str,"ai_tool_calls":list,"finish_reason":str}\\n at the end.
        """
        try:
            turn = start_turn(app, read_message_request(request.get_json(silent=True)))
        except InvalidMessageRequest as error:
            return error_response(str(error), 400)
        if turn is None:
            return Response(event_line(ABANDONED_FINAL_EVENT), mimetype=EVENT_STREAM_MIMETYPE)

        response = Response(stream_with_context(ReplyStream(turn).lines()), mimetype=EVENT_STREAM_MIMETYPE)
        # Headers to reduce buffering in some proxies
        response.headers["Cache-Control"] = "no-cache"
        response.headers["X-Accel-Buffering"] = "no"
        return response

    @app.route("/send_message", methods=["POST"])
    @require_auth
    def send_message() -> ResponseReturnValue:
        """Answer the provided message payload in one piece."""
        try:
            turn = start_turn(app, read_message_request(request.get_json(silent=True)))
        except InvalidMessageRequest as error:
            return error_response(str(error), 400)
        if turn is None:
            return _abandoned_response()

        app.model_requests.enter()
        try:
            return _whole_reply_response(turn)
        except Exception as exc:
            turn.unload_tools_after_error()
            return AppManager.make_response(
                message=str(exc),
                status="error",
                code=500,
                data={"error_source": "server"},
            )
        finally:
            app.model_requests.leave()


@dataclass
class _Reply:
    """A model's whole reply, whichever API gave it."""

    message: str
    tool_calls: List[Dict[str, Any]]
    finish_reason: Any
    metrics: Any


def _whole_reply_response(turn: MessageTurn) -> ResponseReturnValue:
    reply = _reply_of_responses_api(turn) if turn.uses_responses_api else _reply_of_chat_api(turn)
    if turn.is_abandoned:
        return _abandoned_response()
    if reply is None:
        turn.unload_tools_after_error()
        return error_response("No final response event produced", 500)

    turn.app.log_manager.log_ai_response(reply.message)
    tool_calls = turn.prepare_tool_calls(reply.tool_calls)
    turn.app.log_manager.log_ai_tool_calls(tool_calls)
    if reply.finish_reason == "error":
        turn.unload_tools_after_error()
    data = {
        "ai_message": reply.message,
        "ai_tool_calls": tool_calls,
        "finish_reason": reply.finish_reason,
        "metrics": turn.record_metrics(reply.metrics),
        "turn": turn.token,
    }
    return AppManager.make_response(data=cast(JsonValue, data))


def _reply_of_responses_api(turn: MessageTurn) -> Optional[_Reply]:
    """The final event of the Responses API stream, or None when it ends without one."""
    for event in turn.open_stream():
        if isinstance(event, dict) and event.get("type") == "final":
            tool_calls = event.get("ai_tool_calls")
            return _Reply(
                message=str(event.get("ai_message", "")),
                tool_calls=tool_calls if isinstance(tool_calls, list) else [],
                finish_reason=event.get("finish_reason"),
                metrics=event.get("metrics"),
            )
    return None


def _reply_of_chat_api(turn: MessageTurn) -> Optional[_Reply]:
    """The completion of the provider's chat API, or None when the turn was abandoned meanwhile."""
    provider = turn.provider
    # last_response_metrics lives on the shared provider instance, like its conversation
    # history, so it is only reliable while one request per provider runs at a time (the
    # single-user workbench case). The streaming path carries metrics on its final event.
    provider.last_response_metrics = None
    choice = provider.create_chat_completion(turn.request.message, generation=turn.generation)
    if turn.is_abandoned:
        return None
    message = getattr(choice, "message", None)
    content = getattr(message, "content", "")
    return _Reply(
        message=content if isinstance(content, str) else "",
        tool_calls=_tool_calls_with_ids(getattr(message, "tool_calls", None) or []),
        finish_reason=getattr(choice, "finish_reason", None),
        metrics=getattr(provider, "last_response_metrics", None),
    )


def _tool_calls_with_ids(raw_tool_calls: Sequence[Any]) -> List[Dict[str, Any]]:
    """The calls as the client reads them, each with its id so the client can return per-call results."""
    calls = cast(List[Dict[str, Any]], ToolCallProcessor.jsonify_tool_calls(raw_tool_calls))
    for call, raw in zip(calls, raw_tool_calls):
        call["id"] = getattr(raw, "id", None)
    return calls


def _abandoned_response() -> ResponseReturnValue:
    """The reply to a request abandoned by a stop or a new conversation: nothing to show or run."""
    return AppManager.make_response(
        data={"ai_message": "", "ai_tool_calls": [], "finish_reason": "abandoned", "metrics": None}
    )
