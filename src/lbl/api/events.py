"""SSE endpoint (SPEC §9.2, plan-m2 #8, A9).

``GET /api/events`` streams ``trial.status``, ``trial.progress``, ``trial.log``
(batched), ``telemetry``, ``experiment.status``, ``queue.state`` and
``system.alert``. Monotonic ids; ``Last-Event-ID`` (header or query) replays
from the ring buffers; ``?trial_id=`` filters to one trial's ring; a ``:
heartbeat`` comment every 15 s keeps intermediates from dropping idle
connections. Subscribe-before-replay plus id dedupe closes the gap window.
"""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

router = APIRouter()

HEARTBEAT_S = 15.0


def format_event(event: dict) -> str:
    return (f"id: {event['id']}\nevent: {event['type']}\n"
            f"data: {json.dumps(event['data'])}\n\n")


def parse_last_event_id(request: Request, query_id: int = 0) -> int:
    header = request.headers.get("last-event-id")
    if not header:
        return query_id
    try:
        return max(query_id, int(header))
    except ValueError:
        return query_id


@router.get("/events")
async def stream_events(request: Request, trial_id: int | None = None,
                        last_event_id: int = 0):
    bus = request.app.state.events
    start_id = parse_last_event_id(request, last_event_id)
    queue = bus.subscribe()

    async def stream():
        last_id = start_id
        try:
            for event in bus.replay(last_id, trial_id):
                last_id = event["id"]
                yield format_event(event)
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=HEARTBEAT_S)
                except asyncio.TimeoutError:
                    yield ": heartbeat\n\n"
                    continue
                if event["id"] <= last_id:
                    continue  # already replayed from the ring
                last_id = event["id"]
                if trial_id is not None and event["data"].get("trial_id") != trial_id:
                    continue
                yield format_event(event)
        finally:
            bus.unsubscribe(queue)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )