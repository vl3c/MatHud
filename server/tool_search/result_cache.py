"""Keeps the results of recent tool searches for a few minutes."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

from server.functions_definitions import FunctionDefinition

CACHE_TTL = 300  # seconds
CACHE_MAX_SIZE = 100

_search_cache: Dict[str, Tuple[float, List[FunctionDefinition]]] = {}


def cached_results(key: str) -> Optional[List[FunctionDefinition]]:
    """The results stored under a key, unless they are too old."""
    entry = _search_cache.get(key)
    if entry is None:
        return None
    ts, results = entry
    if time.monotonic() - ts > CACHE_TTL:
        _search_cache.pop(key, None)
        return None
    return results


def cache_results(key: str, results: List[FunctionDefinition]) -> None:
    """Store results under a key, in place of the oldest ones when the cache is full."""
    if len(_search_cache) >= CACHE_MAX_SIZE and key not in _search_cache:
        oldest_key = min(_search_cache, key=lambda k: _search_cache[k][0])
        _search_cache.pop(oldest_key, None)
    _search_cache[key] = (time.monotonic(), results)


def clear_search_cache() -> None:
    """Clear the search result cache."""
    _search_cache.clear()
