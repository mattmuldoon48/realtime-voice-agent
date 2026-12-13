"""Public, read-only demo capacity and anonymous, process-local measurements."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from statistics import median

from realtime_voice_agent.demo import DemoAdmissionController

_MIN_SAMPLES = 5
_WINDOW = 100
_CACHE_SECONDS = 15.0


@dataclass(frozen=True, slots=True)
class ConversationSample:
    """Only timings and counts. Do not retain session identifiers or content."""

    first_audio_ms: int
    clears_sent: int


class DemoStatus:
    """One instance per single-worker demo. No background polling or table scans."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._expires = 0.0
        self._capacity = "unknown"
        self._completed = 0
        self._samples: deque[ConversationSample] = deque(maxlen=_WINDOW)

    def record(self, sample: ConversationSample) -> None:
        self._completed += 1
        self._samples.append(sample)

    def metrics(self) -> dict[str, int | None]:
        size = len(self._samples)
        publish = size >= _MIN_SAMPLES
        return {
            "completed": self._completed,
            "sample_size": size,
            "minimum_samples": _MIN_SAMPLES,
            "median_first_audio_ms": (
                round(median(s.first_audio_ms for s in self._samples)) if publish else None
            ),
            "playback_clears": sum(s.clears_sent for s in self._samples) if publish else None,
        }

    def invalidate(self) -> None:
        """A menu admission may have spent the last available slot."""
        self._expires = 0.0

    async def capacity(
        self, admission: DemoAdmissionController, ready: Callable[[], Awaitable[bool]]
    ) -> str:
        # The public lock coalesces requests, never serializes the call path.
        if admission.busy():
            return "busy"
        async with self._lock:
            if admission.busy():
                return "busy"
            if time.monotonic() >= self._expires:
                self._expires = time.monotonic() + _CACHE_SECONDS
                self._capacity = "unknown"
                try:
                    async with asyncio.timeout(4):
                        capacity = await admission.availability()
                        if capacity == "busy":
                            self.invalidate()
                            return "busy"
                        if capacity == "daily_limit" or await ready():
                            self._capacity = capacity
                except Exception:
                    # Cache failures too. Never publish dependency details or stale green.
                    return "unknown"
            if admission.busy():
                return "busy"
            # A menu can spend the final admission while readiness is in flight.
            return self._capacity if time.monotonic() < self._expires else "unknown"
