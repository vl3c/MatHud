"""
MatHud Client-Side Workspace Persistence and State Management System

Client-side workspace manager that runs in the browser using Brython. Manages workspace
operations including saving, loading, listing and deleting workspaces through AJAX
communication with the Flask backend server.

Workspace Operations:
    - Save: Serializes current canvas state (and the chat transcript) and sends to server via AJAX
    - Load: Requests workspace data from server and restores canvas state
    - Load with chat: Also replaces the chat and the AI conversation (user loads via /load;
      the AI's load_workspace tool restores the canvas only)
    - List: Retrieves available workspace names from server storage
    - Delete: Removes workspace files from server persistent storage

Putting a loaded state back on the canvas is ``workspace.restore``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, cast

import json

from browser import ajax, window
from tools.json_safe import loads_json
from workspace.restore.canvas_restorer import CanvasRestorer, describe_problems
from workspace.restore.saved_view import SAVED_VIEW_KEY, view_to_save
from workspace.saved_notation import conversion_note, in_current_notation, with_notation

if TYPE_CHECKING:
    from view.canvas import Canvas
    from chat.chat_persistence_manager import ChatPersistenceManager


class WorkspaceManager:
    """
    Client-side workspace manager that handles workspace operations via AJAX communication.

    This class handles all workspace-related operations and their associated error handling.
    It works with the canvas to save and restore workspace states, including all geometric
    objects and computations. Runs in the browser using Brython.

    Attributes:
        canvas: The canvas instance to manage workspaces for.
        chat_persistence: Saves and restores the chat with workspaces (None: canvas only).
    """

    def __init__(self, canvas: "Canvas") -> None:
        """Initialize workspace manager with canvas reference."""
        self.canvas: "Canvas" = canvas
        self.chat_persistence: Optional["ChatPersistenceManager"] = None

    def set_chat_persistence(self, chat_persistence: Optional["ChatPersistenceManager"]) -> None:
        """Save the chat with workspaces and restore it on user loads (None turns that off)."""
        self.chat_persistence = chat_persistence

    def save_workspace(self, name: Optional[str] = None) -> str:
        """
        Save the current workspace state to server via AJAX.

        Serializes the complete canvas state including all geometric objects,
        computations, and settings, then sends it to the Flask backend server
        for persistent storage.

        Args:
            name (str, optional): Name for the workspace. If None, saves as "current".

        Returns:
            str: Success or error message from the save operation.
        """

        def on_complete(req: Any) -> str:
            return self._parse_save_workspace_response(req, name)

        return self._execute_sync_json_request(
            method="POST",
            url="/save_workspace",
            payload=self._build_save_workspace_payload(name),
            on_complete=on_complete,
            error_prefix="Error saving workspace",
        )

    def _parse_save_workspace_response(self, req: Any, name: Optional[str]) -> str:
        try:
            response = self._response_from_request(req)
            if self._response_is_success(response):
                return f'Workspace "{name if name else "current"}" saved successfully.'
            return self._format_workspace_error("saving", response)
        except Exception as e:
            return f"Error saving workspace: {str(e)}"

    def _build_save_workspace_payload(self, name: Optional[str]) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "state": self.snapshot_canvas_state(),
            "name": name,
        }
        if self.chat_persistence is not None:
            payload["chat"] = self.chat_persistence.export_chat_state()
        return payload

    def snapshot_canvas_state(self) -> Dict[str, Any]:
        """The canvas state as a saved workspace stores it (the browser-storage backup and /export use it too)."""
        state: Dict[str, Any] = self.canvas.get_canvas_state()
        # Bars are derived from their plot, which rebuilds them on load.
        state.pop("Bars", None)
        state[SAVED_VIEW_KEY] = view_to_save(self.canvas)
        marked: Dict[str, Any] = with_notation(state)
        return marked

    def restore_canvas_state(self, state: Dict[str, Any]) -> List[str]:
        """Replace the canvas with a state from ``snapshot_canvas_state``, as one undo step.

        A state in an older notation is converted first (``workspace.saved_notation``).
        Returns what could not be restored; ``describe_problems`` words it for the user.
        """
        problems: List[str] = CanvasRestorer(self.canvas).restore(in_current_notation(state))
        return problems

    def load_workspace(self, name: Optional[str] = None) -> str:
        """
        Load and restore workspace state from server.

        Requests workspace data from the Flask backend server via AJAX and
        restores the complete canvas state including all geometric objects
        and computations in the correct dependency order.

        This is the AI's ``load_workspace`` tool, which can run in the middle of a
        turn, so it restores the canvas only and leaves the chat and the AI
        conversation alone. When the workspace has a saved chat, the result says
        so and names the ``/load`` command that restores it.

        Args:
            name (str, optional): Name of the workspace to load. If None, loads default.

        Returns:
            str: Success or error message from the load operation.
        """
        return self._load_workspace(name, restore_chat=False)

    def load_workspace_with_chat(self, name: Optional[str] = None) -> str:
        """
        Load a workspace the user asked for: the canvas, the chat and the AI conversation.

        The saved chat replaces the current one, as the saved canvas replaces the
        current canvas; a workspace saved without a chat starts an empty chat.

        Args:
            name (str, optional): Name of the workspace to load. If None, loads default.

        Returns:
            str: Success or error message from the load operation.
        """
        return self._load_workspace(name, restore_chat=True)

    def _load_workspace(self, name: Optional[str], restore_chat: bool) -> str:
        def on_complete(req: Any) -> str:
            return self._parse_load_workspace_response(req, name, restore_chat)

        return self._execute_sync_request(
            method="GET",
            url=self._load_workspace_url(name),
            on_complete=on_complete,
            error_prefix="Error loading workspace",
        )

    @staticmethod
    def _load_workspace_url(name: Optional[str]) -> str:
        """The load URL, with the name percent-encoded.

        Unencoded, "a&x=1" or "a#b" loaded workspace "a" and "%41" loaded "A"; encoded, the
        server sees the name as given and rejects it as invalid. Save and delete send the
        name in a JSON body, and list takes no name, so this is the only URL carrying one.
        """
        if not name:
            return "/load_workspace"
        return f"/load_workspace?name={window.encodeURIComponent(str(name))}"

    def _parse_load_workspace_response(self, req: Any, name: Optional[str], restore_chat: bool = False) -> str:
        return self._parse_workspace_response(
            req=req,
            action_gerund="loading",
            on_success=lambda response: self._build_load_workspace_success_message(response, name, restore_chat),
            exception_prefix="Error loading workspace",
        )

    def _build_load_workspace_success_message(
        self,
        response: Dict[str, Any],
        name: Optional[str],
        restore_chat: bool = False,
    ) -> str:
        state = self._workspace_state_from_response(response)
        if not state:
            return "Error loading workspace: No state data found in response"
        problems = self.restore_canvas_state(state)
        outcome = f"loaded, but {describe_problems(problems)}" if problems else "loaded successfully."
        message = f'Workspace "{name if name else "current"}" {outcome}'
        chat_note = self._restore_or_describe_chat(response, name, restore_chat)
        return " ".join(part for part in (message, conversion_note(state), chat_note) if part)

    def _restore_or_describe_chat(self, response: Dict[str, Any], name: Optional[str], restore_chat: bool) -> str:
        chat = self._workspace_chat_from_response(response)
        if restore_chat and self.chat_persistence is not None:
            return str(self.chat_persistence.restore_chat_state(chat))
        return self._describe_unrestored_chat(chat, name)

    def _describe_unrestored_chat(self, chat: Any, name: Optional[str]) -> str:
        count = self._saved_chat_message_count(chat)
        if not count:
            return ""
        noun = "message" if count == 1 else "messages"
        command = f"/load {name}" if name else "/load"
        return f"Its saved chat ({count} {noun}) was not restored; the user can restore it with {command}."

    @staticmethod
    def _saved_chat_message_count(chat: Any) -> int:
        messages = chat.get("messages") if isinstance(chat, dict) else None
        return len(messages) if isinstance(messages, list) else 0

    def list_workspaces(self) -> str:
        """
        Retrieve list of available workspace names from server storage.

        Sends an AJAX request to the Flask backend to get all available
        workspace names that can be loaded.

        Returns:
            str: Comma-separated list of workspace names, or 'None' if empty.
        """

        def on_complete(req: Any) -> str:
            return self._parse_list_workspaces_response(req)

        return self._execute_sync_request(
            method="GET",
            url="/list_workspaces",
            on_complete=on_complete,
            error_prefix="Error listing workspaces",
        )

    def _parse_list_workspaces_response(self, req: Any) -> str:
        return self._parse_workspace_response(
            req=req,
            action_gerund="listing",
            on_success=self._build_list_workspaces_success_message,
            exception_prefix="Error listing workspaces",
        )

    def _build_list_workspaces_success_message(self, response: Dict[str, Any]) -> str:
        workspaces = self._workspace_list_from_response(response)
        return ", ".join(workspaces) if workspaces else "None"

    def delete_workspace(self, name: str) -> str:
        """
        Remove workspace from server persistent storage.

        Sends an AJAX request to the Flask backend to permanently delete
        the specified workspace from storage.

        Args:
            name (str): Name of the workspace to delete.

        Returns:
            str: Success or error message from the delete operation.
        """

        def on_complete(req: Any) -> str:
            return self._parse_delete_workspace_response(req, name)

        # POST + JSON body (not GET) so cross-site pages cannot trigger deletes.
        return self._execute_sync_json_request(
            method="POST",
            url="/delete_workspace",
            payload={"name": name},
            on_complete=on_complete,
            error_prefix="Error deleting workspace",
        )

    def _parse_delete_workspace_response(self, req: Any, name: str) -> str:
        return self._parse_workspace_response(
            req=req,
            action_gerund="deleting",
            on_success=lambda _response: f'Workspace "{name}" deleted successfully.',
            exception_prefix="Error deleting workspace",
        )

    def _parse_workspace_response(
        self,
        req: Any,
        action_gerund: str,
        on_success: Callable[[Dict[str, Any]], str],
        exception_prefix: str,
    ) -> str:
        try:
            response = self._response_from_request(req)
            if self._response_is_success(response):
                return on_success(response)
            return self._format_workspace_error(action_gerund, response)
        except Exception as e:
            return f"{exception_prefix}: {str(e)}"

    def _response_from_request(self, req: Any) -> Dict[str, Any]:
        return cast(Dict[str, Any], loads_json(req.text))

    def _response_is_success(self, response: Dict[str, Any]) -> bool:
        return bool(response.get("status") == "success")

    def _workspace_state_from_response(self, response: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        return cast(Optional[Dict[str, Any]], response.get("data", {}).get("state"))

    def _workspace_chat_from_response(self, response: Dict[str, Any]) -> Any:
        data = response.get("data")
        return data.get("chat") if isinstance(data, dict) else None

    def _workspace_list_from_response(self, response: Dict[str, Any]) -> List[str]:
        return cast(List[str], response.get("data", []))

    def _format_workspace_error(self, action_gerund: str, response: Dict[str, Any]) -> str:
        return f"Error {action_gerund} workspace: {response.get('message')}"

    def _execute_sync_request(
        self,
        method: str,
        url: str,
        on_complete: Callable[[Any], str],
        error_prefix: str,
    ) -> str:
        req = self._build_sync_request(on_complete, error_prefix)
        self._open_and_send_sync_request(req, method, url)
        return self._finalize_sync_request(req, on_complete)

    def _execute_sync_json_request(
        self,
        method: str,
        url: str,
        payload: Dict[str, Any],
        on_complete: Callable[[Any], str],
        error_prefix: str,
    ) -> str:
        req = self._build_sync_request(on_complete, error_prefix)
        self._open_and_send_sync_json_request(req, method, url, payload)
        return self._finalize_sync_request(req, on_complete)

    def _build_sync_request(
        self,
        on_complete: Callable[[Any], str],
        error_prefix: str,
    ) -> Any:
        # on_complete is not bound to the "complete" event: the request is synchronous and
        # _finalize_sync_request calls it once. Binding it too ran it twice, so a load restored
        # the workspace twice and pushed a second undo entry holding the loaded state.
        req: Any = ajax.Ajax()
        req.bind("error", lambda e: f"{error_prefix}: {e.text}")
        return req

    def _open_and_send_sync_request(self, req: Any, method: str, url: str) -> None:
        req.open(method, url, False)  # Set to synchronous
        req.send()

    def _open_and_send_sync_json_request(
        self,
        req: Any,
        method: str,
        url: str,
        payload: Dict[str, Any],
    ) -> None:
        req.open(method, url, False)  # Set to synchronous
        req.set_header("Content-Type", "application/json")
        req.send(json.dumps(payload))

    def _finalize_sync_request(self, req: Any, on_complete: Callable[[Any], str]) -> str:
        return on_complete(req)
