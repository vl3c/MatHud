"""Slows down guessing the access code: a pause per address and a ceiling over all addresses."""

from __future__ import annotations

from typing import Dict, List, Optional

# Per-IP cooldown between consecutive failed login attempts (seconds).
LOGIN_ATTEMPT_COOLDOWN_SECONDS: float = 5.0
# Prune the per-IP tracking dict once it grows past this many entries.
LOGIN_ATTEMPTS_CLEANUP_THRESHOLD: int = 1000
# Entries older than this (seconds) are removed during cleanup.
LOGIN_ATTEMPTS_CLEANUP_AGE_SECONDS: float = 3600.0
# Global failed-attempt ceiling, independent of source IP. Because per-IP limiting
# keys on request.remote_addr, an attacker behind spoofed X-Forwarded-For headers or
# a distributed set of sources could otherwise brute-force the 6-digit PIN. Once this
# many failures occur across ALL IPs within the rolling window, every login attempt is
# rejected with HTTP 429 until the window drains.
GLOBAL_FAILED_ATTEMPTS_WINDOW_SECONDS: float = 300.0  # 5-minute rolling window
GLOBAL_FAILED_ATTEMPTS_LIMIT: int = 50


class LoginLimiter:
    """Remembers failed logins, by address and over all addresses. Times are ``time.time()`` seconds."""

    def __init__(self) -> None:
        self._last_failure_by_ip: Dict[str, float] = {}
        self._recent_failures: List[float] = []

    def is_locked_for_everyone(self, now: float) -> bool:
        """True once the failures of all addresses within the window reach the ceiling."""
        cutoff = now - GLOBAL_FAILED_ATTEMPTS_WINDOW_SECONDS
        while self._recent_failures and self._recent_failures[0] < cutoff:
            self._recent_failures.pop(0)
        return len(self._recent_failures) >= GLOBAL_FAILED_ATTEMPTS_LIMIT

    def record_failure(self, client_ip: str, now: float) -> Optional[float]:
        """Count a failed attempt; the seconds left when the address is still in its pause, else None.

        A failure during the pause does not extend it.
        """
        self._recent_failures.append(now)
        last_failure = self._last_failure_by_ip.get(client_ip)
        if last_failure is not None and now - last_failure < LOGIN_ATTEMPT_COOLDOWN_SECONDS:
            return LOGIN_ATTEMPT_COOLDOWN_SECONDS - (now - last_failure)
        self._last_failure_by_ip[client_ip] = now
        self._forget_old_addresses(now)
        return None

    def forget(self, client_ip: str) -> None:
        """Lift the pause of an address that logged in."""
        self._last_failure_by_ip.pop(client_ip, None)

    def reset(self) -> None:
        """Forget every failure (used by tests)."""
        self._last_failure_by_ip.clear()
        self._recent_failures.clear()

    def _forget_old_addresses(self, now: float) -> None:
        """Prune stale addresses once the tracking dict grows too large."""
        if len(self._last_failure_by_ip) <= LOGIN_ATTEMPTS_CLEANUP_THRESHOLD:
            return
        cutoff = now - LOGIN_ATTEMPTS_CLEANUP_AGE_SECONDS
        for ip, timestamp in list(self._last_failure_by_ip.items()):
            if timestamp < cutoff:
                del self._last_failure_by_ip[ip]


# One per process: the counts must not differ between modules or requests.
login_limiter = LoginLimiter()
