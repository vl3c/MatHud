"""Startup steps that only log when an import breaks must still work.

``discover_providers`` skips a provider whose module does not import, and a SymPy worker that
does not start reads as "SymPy is unavailable", so the app would run on with less than it has.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import unittest

from server.sympy_engine import PROJECT_ROOT, SympyEngine

# In a fresh interpreter: other tests import the provider modules themselves.
_LIST_PROVIDERS = """
from server.providers import ProviderRegistry, discover_providers
from server.providers.local.registry import LocalProviderRegistry
discover_providers()
print(sorted(ProviderRegistry.get_registered_providers()), LocalProviderRegistry.get_registered_providers())
"""


class TestQuietStartupFailures(unittest.TestCase):
    def test_every_provider_registers(self) -> None:
        listing = subprocess.run(
            [sys.executable, "-c", _LIST_PROVIDERS], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60
        )
        self.assertEqual(listing.returncode, 0, listing.stderr)
        self.assertEqual(listing.stdout.strip(), "['anthropic', 'openrouter'] ['local_agent']")

    @unittest.skipUnless(importlib.util.find_spec("sympy"), "SymPy is not installed")
    def test_the_sympy_worker_answers(self) -> None:
        engine = SympyEngine()
        self.addCleanup(engine.close)
        answer = engine.compute("derive", {"expression": "x^2", "variable": "x"})
        self.assertNotIn("unavailable", answer)
        self.assertIn("2*x", str(answer))


if __name__ == "__main__":
    unittest.main()
