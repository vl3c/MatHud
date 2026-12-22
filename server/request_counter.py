"""How many model requests are running."""

from __future__ import annotations

import threading


class RequestCounter:
    """Counts the model requests that are running (thread-safe)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count = 0

    @property
    def count(self) -> int:
        return self._count

    def enter(self) -> None:
        with self._lock:
            self._count += 1

    def leave(self) -> None:
        with self._lock:
            self._count = max(self._count - 1, 0)
