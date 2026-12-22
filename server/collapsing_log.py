"""A log that writes a message repeated many times in a row only once, with its count."""

from __future__ import annotations

import logging
from typing import Optional


class CollapsingLog:
    """Logs messages to the console and a logger, collapsing consecutive duplicates.

    The latest message is held back until a different one arrives or ``flush`` is called.
    """

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger
        self._message: Optional[str] = None
        self._count = 0

    def add(self, message: str) -> None:
        if message == self._message:
            self._count += 1
            return
        self.flush()
        self._message = message
        self._count = 1

    def flush(self) -> None:
        """Write the message held back, if any."""
        if self._message is None:
            return
        text = f"{self._message} (x{self._count})" if self._count > 1 else self._message
        print(text)  # Console output
        self._logger.info(text)  # File logging
        self._message = None
