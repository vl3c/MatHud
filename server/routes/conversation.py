"""Starting, restoring and stopping the AI conversation."""

from __future__ import annotations

from flask import request
from flask.typing import ResponseReturnValue

from server.app_manager import AppManager, MatHudFlask
from server.provider_lookup import conversation_apis
from server.routes.auth import require_auth
from server.routes.responses import error_response
from server.workspace_chat import build_restored_history, sanitize_chat_record


def register(app: MatHudFlask) -> None:
    @app.route("/new_conversation", methods=["POST"])
    @require_auth
    def new_conversation_route() -> ResponseReturnValue:
        """Reset the AI conversation history for a new session."""
        try:
            for api in conversation_apis(app):
                api.reset_conversation()
            app.log_manager.log_new_session()
            return AppManager.make_response(message="New conversation started.")
        except Exception as e:
            return error_response(str(e), 500)

    @app.route("/restore_conversation", methods=["POST"])
    @require_auth
    def restore_conversation_route() -> ResponseReturnValue:
        """Replace the AI conversation history with one rebuilt from a saved chat.

        Expects a JSON body ``{"chat": <saved chat or null>, "ai_model": <optional id>}``.
        A null chat starts an empty conversation. Like ``/delete_workspace``, it needs a
        JSON content type so other sites cannot trigger it with simple cross-site requests.
        """
        try:
            if not request.is_json:
                return error_response("Expected a JSON request body", 415)
            data = request.get_json(silent=True)
            if not isinstance(data, dict):
                return error_response("Invalid request body", 400)
            model_id = data.get("ai_model")
            history = build_restored_history(sanitize_chat_record(data.get("chat")))
            for api in conversation_apis(app, model_id if isinstance(model_id, str) else None):
                api.restore_conversation(history)
            app.conversation_api = app.ai_api  # a provider created later gets the restored chat from it
            app.log_manager.log_new_session()
            return AppManager.make_response(
                message="Conversation restored.",
                data={"restored_turns": len(history)},
            )
        except Exception as e:
            return error_response(str(e), 500)

    @app.route("/save_partial_response", methods=["POST"])
    @require_auth
    def save_partial_response() -> ResponseReturnValue:
        """Save a partial AI response that was interrupted by the user."""
        try:
            request_payload = request.get_json(silent=True)
            if not isinstance(request_payload, dict):
                return error_response("Invalid request body", 400)

            partial_message = request_payload.get("partial_message", "")
            if not isinstance(partial_message, str):
                return error_response("Invalid partial message", 400)

            # A stop or client timeout sends the turn the server gave it: only that
            # provider's turn is abandoned, and only while it is still the current one,
            # so a stop that arrives after the next message cannot drop that message.
            turn = request_payload.get("turn")
            if isinstance(turn, str) and turn:
                abandoned = [
                    api for api in conversation_apis(app) if api.conversation.abandon_turn(turn, partial_message)
                ]
                if abandoned:
                    return AppManager.make_response(message="Partial response saved.")
                return AppManager.make_response(message="The turn already ended; nothing to stop.")

            # Without a turn (the stop came before the server answered at all), notify all
            # APIs so each abandons its request in flight and keeps the partial text.
            # The base class skips appending empty text.
            for api in conversation_apis(app):
                api.conversation.add_partial_reply(partial_message)

            return AppManager.make_response(message="Partial response saved.")
        except Exception as e:
            return error_response(str(e), 500)
