"""Development views of the conversation history and the canvas summaries."""

from __future__ import annotations

from typing import Any, Dict, cast

from flask import request
from flask.typing import ResponseReturnValue

from server.app_manager import AppManager, JsonValue, MatHudFlask
from server.canvas_state_summarizer import compare_canvas_states
from server.openai_api_base import OpenAIAPIBase
from server.routes.auth import require_auth
from server.routes.responses import error_response


def register(app: MatHudFlask) -> None:
    @app.route("/api/debug/conversation", methods=["GET"])
    @require_auth
    def debug_conversation() -> ResponseReturnValue:
        """Debug endpoint to view conversation history for all providers.

        Returns the message history for debugging purposes.
        """
        provider_name = request.args.get("provider")

        histories: Dict[str, OpenAIAPIBase] = {"ai_api": app.ai_api, "responses_api": app.responses_api}
        histories.update(
            (name, provider) for name, provider in app.providers.items() if not provider_name or name == provider_name
        )
        result = {name: _summarize_history(provider) for name, provider in histories.items()}
        return AppManager.make_response(data=cast(JsonValue, result))

    @app.route("/api/debug/canvas-state-comparison", methods=["POST"])
    @require_auth
    def debug_canvas_state_comparison() -> ResponseReturnValue:
        """Development-only endpoint for full vs summary canvas-state comparison."""
        if AppManager.is_deployed():
            return error_response("Not found", 404)

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return error_response("Invalid request body", 400)

        canvas_state = payload.get("canvas_state")
        if not isinstance(canvas_state, dict):
            return error_response("canvas_state must be an object", 400)

        comparison = compare_canvas_states(canvas_state)
        return AppManager.make_response(data=cast(JsonValue, comparison))


def _summarize_history(provider: OpenAIAPIBase) -> Dict[str, Any]:
    return {
        "model": str(provider.model),
        "message_count": len(provider.messages),
        "messages": [_summarize_message(message) for message in provider.messages[-20:]],
    }


def _summarize_message(msg: Dict[str, Any]) -> Dict[str, Any]:
    """Summarize a message for display, truncating long content."""
    summary: Dict[str, Any] = {"role": msg.get("role", "unknown")}

    content = msg.get("content", "")
    if isinstance(content, str):
        summary["content"] = content[:500] + "..." if len(content) > 500 else content
    elif isinstance(content, list):
        summary["content"] = f"[{len(content)} content blocks]"
    else:
        summary["content"] = str(content)[:200]

    if "tool_calls" in msg:
        tool_calls = msg["tool_calls"]
        summary["tool_calls"] = [
            {
                "id": tc.get("id", "?"),
                "name": tc.get("function", {}).get("name", "?"),
                "args_preview": tc.get("function", {}).get("arguments", "")[:100],
            }
            for tc in tool_calls
        ]

    if "tool_call_id" in msg:
        summary["tool_call_id"] = msg["tool_call_id"]

    return summary
