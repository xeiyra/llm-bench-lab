"""Queue endpoints (SPEC §9.1, plan-m2 #9): state + pause/resume.

The M2 queue is global (one GPU worker); pause finishes the current trial then
stops dequeuing (A11), resume clears pause and any halt.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

router = APIRouter()


def _queue(request: Request):
    queue = getattr(request.app.state, "queue", None)
    if queue is None:
        raise HTTPException(status_code=503, detail="queue not available")
    return queue


@router.get("/queue")
def get_queue(request: Request) -> dict:
    return _queue(request).state_dict()


@router.post("/queue/pause")
def pause_queue(request: Request) -> dict:
    queue = _queue(request)
    queue.pause()
    return queue.state_dict()


@router.post("/queue/resume")
def resume_queue(request: Request) -> dict:
    queue = _queue(request)
    queue.resume()
    return queue.state_dict()