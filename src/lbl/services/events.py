"""Event bus for SSE (SPEC §9.2, plan-m2 #8, A9).

One global ring (monotonic ids, the replay source) plus per-trial rings
(``/api/events?trial_id=`` filters). ``emit`` runs on the event-loop thread
(worker/runner callbacks); slow subscribers drop events — the rings replay
gaps. Heartbeats and ``Last-Event-ID`` replay live in the API layer.
"""

from __future__ import annotations

import asyncio
import itertools
from collections import deque
from typing import Any

DEFAULT_RING_SIZE = 2000
DEFAULT_TRIAL_RING_SIZE = 500


class EventBus:
    def __init__(self, ring_size: int = DEFAULT_RING_SIZE,
                 trial_ring_size: int = DEFAULT_TRIAL_RING_SIZE):
        self._ids = itertools.count(1)
        self._global_ring: deque[dict[str, Any]] = deque(maxlen=ring_size)
        self._trial_rings: dict[int, deque[dict[str, Any]]] = {}
        self._trial_ring_size = trial_ring_size
        self._subscribers: set[asyncio.Queue] = set()

    def emit(self, event_type: str, data: dict[str, Any]) -> dict[str, Any]:
        event = {"id": next(self._ids), "type": event_type, "data": data}
        self._global_ring.append(event)
        trial_id = data.get("trial_id")
        if trial_id is not None:
            ring = self._trial_rings.setdefault(
                int(trial_id), deque(maxlen=self._trial_ring_size))
            ring.append(event)
        for subscriber in list(self._subscribers):
            try:
                subscriber.put_nowait(event)
            except asyncio.QueueFull:
                pass  # slow consumer: ring replay covers the gap
        return event

    def replay(self, after_id: int = 0, trial_id: int | None = None) -> list[dict[str, Any]]:
        """Ring events with id > ``after_id`` (Last-Event-ID replay), optionally
        filtered to one trial."""
        source = (self._trial_rings.get(int(trial_id), ()) if trial_id is not None
                  else self._global_ring)
        return [event for event in source if event["id"] > after_id]

    def subscribe(self, maxsize: int = 256) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        self._subscribers.discard(queue)

    def state(self) -> dict[str, Any]:
        return {
            "last_id": self._global_ring[-1]["id"] if self._global_ring else 0,
            "buffered": len(self._global_ring),
            "subscribers": len(self._subscribers),
        }