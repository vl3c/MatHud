"""Names of tools that no longer exist, shared with the browser (static/client/constants.py)."""

from __future__ import annotations

from importlib import import_module
from typing import Dict

from server.mirror_client_modules import SERVER_CONSTANTS_MODULE, ensure_client_constants_available

ensure_client_constants_available()

# Retired delete tool -> the object_type delete_object takes for the same objects
RETIRED_DELETE_TOOLS: Dict[str, str] = import_module(SERVER_CONSTANTS_MODULE).RETIRED_DELETE_TOOLS
