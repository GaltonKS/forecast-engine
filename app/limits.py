"""Counters with a time window, for lockouts and rate limits.

Stored in Valkey when the job queue is Valkey, so a limit holds across API
instances. Otherwise (local dev, tests) in this process's memory.

    counter.hit("signin:sam@acme.test", window=timedelta(minutes=15))  -> count so far
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import timedelta

log = logging.getLogger("forecast_api")


class MemoryCounter:
    def __init__(self) -> None:
        self._data: dict[str, tuple[int, float]] = {}  # key -> (count, expires at, monotonic)
        self._lock = threading.Lock()

    def _live(self, key: str) -> tuple[int, float] | None:
        entry = self._data.get(key)
        if entry and entry[1] <= time.monotonic():
            del self._data[key]
            return None
        return entry

    def hit(self, key: str, window: timedelta) -> int:
        """Add one. The window starts at the first hit and isn't extended by later ones."""
        with self._lock:
            entry = self._live(key)
            count, expires = entry if entry else (0, time.monotonic() + window.total_seconds())
            self._data[key] = (count + 1, expires)
            return count + 1

    def get(self, key: str) -> int:
        with self._lock:
            entry = self._live(key)
            return entry[0] if entry else 0

    def reset(self, key: str) -> None:
        with self._lock:
            self._data.pop(key, None)


class ValkeyCounter:
    """Fails open: if Valkey can't be reached the limit isn't applied (and an
    error is logged), so an outage doesn't lock every user out."""

    PREFIX = "fe:limit:"

    def __init__(self, url: str) -> None:
        import redis  # installed with celery[redis]

        self._r = redis.Redis.from_url(url, socket_timeout=2, socket_connect_timeout=2)

    def hit(self, key: str, window: timedelta) -> int:
        k = self.PREFIX + key
        try:
            pipe = self._r.pipeline()
            pipe.incr(k)
            pipe.expire(k, int(window.total_seconds()), nx=True)
            return int(pipe.execute()[0])
        except Exception:
            log.exception("rate limit counter unavailable")
            return 0

    def get(self, key: str) -> int:
        try:
            return int(self._r.get(self.PREFIX + key) or 0)
        except Exception:
            log.exception("rate limit counter unavailable")
            return 0

    def reset(self, key: str) -> None:
        try:
            self._r.delete(self.PREFIX + key)
        except Exception:
            log.exception("rate limit counter unavailable")


def make_counter(broker_url: str | None):
    if broker_url and broker_url.startswith(("redis://", "rediss://")):
        return ValkeyCounter(broker_url)
    return MemoryCounter()
