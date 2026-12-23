"""Saving, loading, listing and deleting workspaces."""

from __future__ import annotations

from typing import Optional, cast

from flask import request
from flask.typing import ResponseReturnValue

from server.app_manager import AppManager, JsonValue, MatHudFlask
from server.routes.auth import require_auth
from server.routes.responses import error_response
from server.workspace_manager import INVALID_WORKSPACE_NAME


def register(app: MatHudFlask) -> None:
    @app.route("/save_workspace", methods=["POST"])
    @require_auth
    def save_workspace_route() -> ResponseReturnValue:
        """Save the current workspace state, with the chat transcript when one is sent."""
        try:
            data = request.get_json(silent=True)
            if not isinstance(data, dict):
                return error_response("Invalid request body", 400)

            state = data.get("state")
            name = data.get("name")
            chat = data.get("chat")

            if name is not None and not isinstance(name, str):
                return error_response("Workspace name must be a string", 400)
            if name is not None and not app.workspace_manager.is_safe_workspace_name(name):
                return error_response(INVALID_WORKSPACE_NAME, 400)
            if chat is not None and not isinstance(chat, dict):
                return error_response("Workspace chat must be an object", 400)

            success = app.workspace_manager.save_workspace(state, name, chat=chat)
            if success:
                return AppManager.make_response(message="Workspace saved successfully")
            else:
                return error_response("Failed to save workspace", 500)
        except Exception as e:
            return error_response(str(e), 500)

    @app.route("/load_workspace", methods=["GET"])
    @require_auth
    def load_workspace_route() -> ResponseReturnValue:
        """Load a workspace state and its saved chat (``null`` when it has none).

        Loading has no effect on the AI conversation; the client restores it
        separately through ``/restore_conversation`` when the user loads a workspace.
        """
        try:
            name = request.args.get("name")
            record = app.workspace_manager.load_workspace_record(name)
            chat = cast(Optional[JsonValue], record.get("chat"))

            return AppManager.make_response(data={"state": record["state"], "chat": chat})
        except FileNotFoundError as e:
            return error_response(str(e), 404)
        except Exception as e:
            return error_response(str(e), 500)

    @app.route("/list_workspaces", methods=["GET"])
    @require_auth
    def list_workspaces_route() -> ResponseReturnValue:
        """List all saved workspaces."""
        try:
            workspaces = app.workspace_manager.list_workspaces()
            return AppManager.make_response(data=cast(JsonValue, workspaces))
        except Exception as e:
            return error_response(str(e), 500)

    @app.route("/delete_workspace", methods=["POST"])
    @require_auth
    def delete_workspace_route() -> ResponseReturnValue:
        """Delete a workspace.

        Requires POST with a JSON body: a JSON content type forces a CORS preflight,
        so other sites cannot trigger deletes with simple cross-site requests.
        """
        try:
            if not request.is_json:
                return error_response("Expected a JSON request body", 415)
            data = request.get_json(silent=True)
            name = data.get("name") if isinstance(data, dict) else None
            if not name or not isinstance(name, str):
                return error_response("Workspace name is required", 400)
            if not app.workspace_manager.is_safe_workspace_name(name):
                return error_response(INVALID_WORKSPACE_NAME, 400)

            success = app.workspace_manager.delete_workspace(name)
            if success:
                return AppManager.make_response(message="Workspace deleted successfully")
            else:
                return error_response("Failed to delete workspace", 404)
        except Exception as e:
            return error_response(str(e), 500)
