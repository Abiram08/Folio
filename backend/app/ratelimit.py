"""Sliding-window rate limits, kept in memory.

One API instance serves the demo, so memory is enough; with several instances, move the windows to
Redis. Limits apply per signed-in user and per client IP: guest accounts are free to create, so the
IP limit is what stops one visitor from making many accounts to get around the per-user limit.
"""
import math
import threading
import time
from collections import deque

from fastapi import HTTPException

_MAX_KEYS = 50_000


class SlidingWindow:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str, limit: int, window_s: float, now: float | None = None) -> float:
        """Counts one request. Returns 0 if it's allowed, else the seconds until one is."""
        return self.hit_all([(key, limit, window_s)], now)

    def hit_all(self, rules: list[tuple[str, int, float]], now: float | None = None) -> float:
        """Counts one request against every rule, or against none if any rule is full: a request
        refused by the per-user limit must not use up the per-IP allowance too."""
        now = time.monotonic() if now is None else now
        with self._lock:
            wait = 0.0
            for key, limit, window_s in rules:
                q = self._hits.setdefault(key, deque())
                while q and q[0] <= now - window_s:
                    q.popleft()
                if len(q) >= limit:
                    wait = max(wait, q[0] + window_s - now)
            if wait > 0:
                return wait
            for key, _, _ in rules:
                self._hits[key].append(now)
            if rules and len(self._hits) > _MAX_KEYS:
                self._prune(now, max(w for _, _, w in rules))
            return 0.0

    def _prune(self, now: float, window_s: float) -> None:
        for k in [k for k, q in self._hits.items() if not q or q[-1] <= now - window_s]:
            del self._hits[k]

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


_windows = SlidingWindow()


def enforce(action: str, rules: list[tuple[str, int, float]], message: str) -> None:
    """rules: (who, limit, window seconds). who is "user:<id>" or "ip:<addr>"; empty who is skipped.
    Raises 429 with Retry-After when any rule is over its limit."""
    wait = _windows.hit_all([(f"{action}:{who}", limit, window_s)
                             for who, limit, window_s in rules if who and limit > 0])
    if wait > 0:
        seconds = max(1, math.ceil(wait))
        raise HTTPException(429, f"{message} Try again in {seconds} s.",
                            headers={"Retry-After": str(seconds)})


def reset() -> None:
    _windows.reset()
