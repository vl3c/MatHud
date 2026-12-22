"""Every import in the browser code names a module that exists, and a name that module has.

Several client modules import inside functions or inside ``try`` blocks that fall back quietly
(the renderer factory drops to SVG, for example), so a wrong path may never raise in the app.
The modules import ``browser``, so they are read with ``ast``.
"""

from __future__ import annotations

import ast
import os
import re
import sys
import unittest
from functools import lru_cache
from typing import Iterator, List, Optional, Set, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIENT_ROOT = os.path.join(PROJECT_ROOT, "static", "client")
RENDERER_FACTORY = os.path.join(CLIENT_ROOT, "rendering", "factory.py")

BRYTHON_PACKAGES = {"browser", "javascript"}


def _client_files() -> Iterator[str]:
    for folder, _folders, names in os.walk(CLIENT_ROOT):
        if "type_stubs" in folder or "__pycache__" in folder:
            continue
        for name in names:
            if name.endswith(".py"):
                yield os.path.join(folder, name)


def _module_file(module: str) -> Optional[str]:
    """The file or package of a dotted client module, or None."""
    base = os.path.join(CLIENT_ROOT, *module.split("."))
    for candidate in (base + ".py", os.path.join(base, "__init__.py")):
        if os.path.isfile(candidate):
            return candidate
    return None


@lru_cache(maxsize=None)
def _parsed(path: str) -> ast.Module:
    with open(path, encoding="utf-8") as source:
        return ast.parse(source.read())


@lru_cache(maxsize=None)
def _top_level_names(path: str) -> Set[str]:
    """Names a module binds outside its functions and classes (inside ``if`` and ``try`` too)."""
    names: Set[str] = set()
    pending: List[ast.AST] = list(_parsed(path).body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((alias.asname or alias.name.split(".")[0]) for alias in node.names)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        pending.extend(ast.iter_child_nodes(node))
    return names


def _absolute_module(path: str, node: ast.ImportFrom) -> str:
    if not node.level:
        return node.module or ""
    package = os.path.relpath(os.path.dirname(path), CLIENT_ROOT).split(os.sep)
    parts = package[: len(package) - node.level + 1]
    return ".".join(parts + ([node.module] if node.module else []))


def _is_outside_client(module: str) -> bool:
    top = module.split(".")[0]
    return top in BRYTHON_PACKAGES or (top in sys.stdlib_module_names and _module_file(top) is None)


def _import_problem(path: str, node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Import):
        for alias in node.names:
            if not _is_outside_client(alias.name) and _module_file(alias.name) is None:
                return f"no module {alias.name}"
        return None
    assert isinstance(node, ast.ImportFrom)
    module = _absolute_module(path, node)
    if _is_outside_client(module):
        return None
    module_file = _module_file(module)
    if module_file is None:
        return f"no module {module}"
    for alias in node.names:
        is_submodule = _module_file(f"{module}.{alias.name}") is not None
        if alias.name != "*" and not is_submodule and alias.name not in _top_level_names(module_file):
            return f"{module} has no {alias.name}"
    return None


class TestClientImportPaths(unittest.TestCase):
    def test_every_import_resolves(self) -> None:
        problems: List[str] = []
        checked = 0
        for path in _client_files():
            for node in ast.walk(_parsed(path)):
                if not isinstance(node, (ast.Import, ast.ImportFrom)):
                    continue
                checked += 1
                problem = _import_problem(path, node)
                if problem:
                    problems.append(f"{os.path.relpath(path, PROJECT_ROOT)}:{getattr(node, 'lineno', 0)}: {problem}")
        self.assertGreater(checked, 1000)
        self.assertEqual(problems, [])

    def test_no_client_package_hides_a_standard_module(self) -> None:
        """The client root is on the path of the tests, so ``statistics/`` there would hide the real one."""
        top_level: Set[str] = {name.removesuffix(".py") for name in os.listdir(CLIENT_ROOT)}
        self.assertEqual(top_level & set(sys.stdlib_module_names), set())

    def test_renderer_factory_names_existing_classes(self) -> None:
        with open(RENDERER_FACTORY, encoding="utf-8") as source:
            entries: List[Tuple[str, str]] = re.findall(r'\("(rendering\.\w+)", "(\w+)"\)', source.read())
        self.assertEqual([name for _module, name in entries], ["Canvas2DRenderer", "SvgRenderer"])
        for module, class_name in entries:
            module_file = _module_file(module)
            assert module_file is not None, module
            self.assertIn(class_name, _top_level_names(module_file))


if __name__ == "__main__":
    unittest.main()
