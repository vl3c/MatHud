"""Every tool the browser runs must take the arguments its schema offers.

ResultProcessor calls the tools by keyword, with the names from the schemas in
server/tool_definitions/, and most of them are bound straight to manager methods: a parameter
renamed on one side only would fail with a TypeError when a model first calls the tool.
"""

from __future__ import annotations

import inspect
import unittest
from typing import Any, Callable, Dict, Iterator, Optional, Set
from unittest.mock import MagicMock

from server_tests import client_renderer  # noqa: F401  (browser stub, so the client imports)
from server.functions_definitions import FUNCTIONS
from tools.function_registry import FunctionRegistry
from view.canvas import Canvas


def _callables(tool: Callable[..., Any], seen: Optional[Set[int]] = None) -> Iterator[Callable[..., Any]]:
    """The tool and the functions and methods it wraps (the ones in its closure), without private helpers."""
    seen = set() if seen is None else seen
    if id(tool) in seen:
        return
    seen.add(id(tool))
    if not isinstance(tool, MagicMock) and not tool.__name__.startswith("_"):
        yield tool
    for cell in getattr(tool, "__closure__", None) or ():
        if inspect.isfunction(cell.cell_contents) or inspect.ismethod(cell.cell_contents):
            yield from _callables(cell.cell_contents, seen)


class TestToolSignatures(unittest.TestCase):
    tools: Dict[str, Callable[..., Any]]
    schemas: Dict[str, Dict[str, Any]]

    @classmethod
    def setUpClass(cls) -> None:
        canvas = Canvas(500, 500, draw_enabled=False)
        cls.tools = FunctionRegistry.get_available_functions(canvas, MagicMock(), MagicMock())
        cls.schemas = {
            definition["function"]["name"]: definition["function"].get("parameters") or {} for definition in FUNCTIONS
        }

    def test_every_defined_tool_is_registered(self) -> None:
        self.assertEqual(set(self.schemas) - set(self.tools), set())

    def test_tools_take_the_arguments_of_their_schema(self) -> None:
        for name, schema in self.schemas.items():
            properties = schema.get("properties", {})
            for function in _callables(self.tools[name]):
                with self.subTest(tool=name, function=function.__qualname__):
                    inspect.signature(function).bind(**dict.fromkeys(properties))

    def test_arguments_a_tool_needs_are_required_by_its_schema(self) -> None:
        for name, schema in self.schemas.items():
            required = set(schema.get("required", []))
            for function in _callables(self.tools[name]):
                needed = {
                    parameter.name
                    for parameter in inspect.signature(function).parameters.values()
                    if parameter.default is inspect.Parameter.empty
                    and parameter.kind not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
                }
                with self.subTest(tool=name, function=function.__qualname__):
                    self.assertEqual(needed - required, set())


if __name__ == "__main__":
    unittest.main()
