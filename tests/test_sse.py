"""SSE event-bus tests (plan-m2 A9, deliverable 8): EventBus monotonic ids +
global/per-trial rings + replay + subscribe/unsubscribe + slow-consumer drop,
the SSE wire format, Last-Event-ID parsing (header vs query), the batched
trial-log line splitting, and ``/api/events`` endpoint streaming over
TestClient (S8): Last-Event-ID replay, emit-after-connect delivery,
disconnect unsubscription and ``?trial_id=`` filtering — replacing the
earlier manual ``curl -N`` verification (plan A9 mapping)."""

import json

from fastapi.testclient import TestClient

from lbl.api import events as events_module
from lbl.api.events import HEARTBEAT_S, format_event, parse_last_event_id
from lbl.main import create_app
from lbl.runner.triallog import _TrialLog
from lbl.services.events import EventBus
from m2_support import seed_env


class _Req:
    """Minimal request stub: parse_last_event_id only reads .headers."""

    def __init__(self, headers):
        self.headers = headers


# ---------------------------------------------------------------- EventBus

def test_emit_ids_are_monotonic_and_global_ring_records_all():
    bus = EventBus()
    e1 = bus.emit("trial.status", {"trial_id": 1, "status": "running"})
    e2 = bus.emit("queue.state", {"paused": False})
    e3 = bus.emit("trial.status", {"trial_id": 2, "status": "completed"})
    assert [e1["id"], e2["id"], e3["id"]] == [1, 2, 3]
    assert e1["type"] == "trial.status" and e1["data"]["trial_id"] == 1
    assert len(bus.replay()) == 3  # global ring holds everything


def test_per_trial_ring_filters_replay():
    bus = EventBus()
    bus.emit("trial.status", {"trial_id": 1, "status": "running"})
    bus.emit("trial.status", {"trial_id": 2, "status": "running"})
    bus.emit("telemetry", {"trial_id": 1, "vram_used_mb": 100})
    bus.emit("queue.state", {"paused": False})  # no trial_id -> global only
    t1 = bus.replay(trial_id=1)
    assert [e["type"] for e in t1] == ["trial.status", "telemetry"]
    assert all(e["data"]["trial_id"] == 1 for e in t1)
    assert len(bus.replay()) == 4  # global ring unaffected by the filter


def test_replay_after_id_skips_already_seen():
    bus = EventBus()
    for _ in range(5):
        bus.emit("tick", {})
    assert [e["id"] for e in bus.replay(after_id=3)] == [4, 5]


def test_subscribe_receives_emits_and_unsubscribe_stops():
    bus = EventBus()
    q = bus.subscribe()
    bus.emit("trial.status", {"trial_id": 7, "status": "running"})
    assert q.get_nowait()["data"]["trial_id"] == 7
    bus.unsubscribe(q)
    bus.emit("trial.status", {"trial_id": 7, "status": "completed"})
    assert q.empty()  # no longer subscribed
    assert bus.state()["subscribers"] == 0


def test_slow_subscriber_drops_instead_of_blocking_emit():
    bus = EventBus()
    q = bus.subscribe(maxsize=1)  # tiny queue: the 2nd emit must not block
    bus.emit("a", {})
    bus.emit("b", {})  # QueueFull -> dropped silently, emit returns
    assert q.qsize() == 1
    assert len(bus.replay()) == 2  # ring replay covers the dropped gap


# ------------------------------------------------------------ wire format

def test_format_event_shape():
    bus = EventBus()
    event = bus.emit("trial.log", {"trial_id": 1, "lines": ["a", "b"]})
    text = format_event(event)
    assert text.startswith(f"id: {event['id']}\n")
    assert "event: trial.log\n" in text
    assert text.endswith("\n\n")
    data_line = next(ln for ln in text.splitlines() if ln.startswith("data: "))
    assert json.loads(data_line[len("data: "):]) == {"trial_id": 1, "lines": ["a", "b"]}


def test_heartbeat_interval_is_15_seconds():
    assert HEARTBEAT_S == 15.0


# -------------------------------------------------- Last-Event-ID parsing

def test_parse_last_event_id_header_when_larger():
    assert parse_last_event_id(_Req({"last-event-id": "42"}), query_id=10) == 42


def test_parse_last_event_id_query_when_no_header():
    assert parse_last_event_id(_Req({}), query_id=17) == 17


def test_parse_last_event_id_invalid_header_falls_back_to_query():
    assert parse_last_event_id(_Req({"last-event-id": "not-a-number"}), query_id=5) == 5


def test_parse_last_event_id_query_when_larger_than_header():
    assert parse_last_event_id(_Req({"last-event-id": "3"}), query_id=9) == 9


# ----------------------------------------------------- batched trial log

def test_trial_log_batches_lines_and_splits_chunks(tmp_path):
    batches: list[list[str]] = []
    log = _TrialLog(tmp_path / "trial.log", cap_bytes=1_000_000,
                    batched=batches.append)
    log.line("first")
    log.chunk("par")
    log.chunk("tial\nsecond\nthird")  # "par"+"tial" -> "partial"; split on \n
    log.flush()
    assert batches == [["first", "partial", "second", "third"]]
    batches.clear()
    log.flush()  # nothing pending -> no empty batch
    assert batches == []
    log.close()  # flush the capped writer to disk
    content = (tmp_path / "trial.log").read_text()
    assert "first" in content and "third" in content


def test_trial_log_close_flushes_remaining(tmp_path):
    batches: list[list[str]] = []
    log = _TrialLog(tmp_path / "trial.log", cap_bytes=1_000_000,
                    batched=batches.append)
    log.line("a")
    log.chunk("b\nc")  # "c" has no trailing newline -> stays pending
    log.close()  # flush emits the pending remainder before closing
    assert batches == [["a", "b", "c"]]


# ------------------------------------------------ endpoint streaming (S8)

def make_sse_client(env, monkeypatch):
    """App over the seeded env with a fast heartbeat: the endpoint reads the
    module global at call time, so patching it shrinks heartbeat latency for
    the streaming tests. Bare TestClient (no lifespan) — queue worker idle."""
    monkeypatch.setattr(events_module, "HEARTBEAT_S", 0.05)
    return TestClient(create_app(env["config"]))


def test_endpoint_replays_only_events_after_last_event_id(tmp_path, monkeypatch):
    """Last-Event-ID: 2 over a 3-event ring -> first streamed id is 3."""
    env = seed_env(tmp_path, with_trial=False)
    client = make_sse_client(env, monkeypatch)
    bus = client.app.state.events
    for i in range(3):
        bus.emit("tick", {"n": i})  # ids 1, 2, 3

    ids: list[int] = []
    with client.stream("GET", "/api/events", headers={"Last-Event-ID": "2"}) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.startswith("id:"):
                ids.append(int(line[len("id: "):]))
                break
    assert ids == [3]


def test_endpoint_receives_emits_after_connect(tmp_path, monkeypatch):
    """An emit while the connection is open reaches the client (live queue,
    not the ring): fired after the first heartbeat, it must arrive."""
    env = seed_env(tmp_path, with_trial=False)
    client = make_sse_client(env, monkeypatch)
    bus = client.app.state.events

    received = None
    with client.stream("GET", "/api/events") as resp:
        assert resp.status_code == 200
        fired = False
        heartbeats = 0
        for line in resp.iter_lines():
            if line == ": heartbeat":
                heartbeats += 1
                if not fired:
                    fired = True
                    bus.emit("queue.state", {"paused": True})
            elif line.startswith("data:"):
                received = json.loads(line[len("data: "):])
                break
            if heartbeats > 60:  # ~3s cap: the event must beat the heartbeats
                break
    assert received == {"paused": True}


def test_endpoint_disconnect_unsubscribes(tmp_path, monkeypatch):
    """Teardown: ending the stream context ends the connection, the
    generator's finally-unsubscribe runs and the subscriber count returns to
    0 (the leak guard: a bus that keeps the queue subscribed forever)."""
    env = seed_env(tmp_path, with_trial=False)
    client = make_sse_client(env, monkeypatch)
    bus = client.app.state.events
    assert bus.state()["subscribers"] == 0

    with client.stream("GET", "/api/events") as resp:
        assert resp.status_code == 200
        assert bus.state()["subscribers"] == 1  # subscribe-before-replay
        for line in resp.iter_lines():
            if line == ": heartbeat":
                break  # loop proven live; tear the connection down now
    assert bus.state()["subscribers"] == 0


def test_endpoint_trial_id_filter(tmp_path, monkeypatch):
    """?trial_id=1: replay reads trial 1's ring only, and a later trial-2
    emit is filtered from the live stream (never yielded)."""
    env = seed_env(tmp_path, with_trial=False)
    client = make_sse_client(env, monkeypatch)
    bus = client.app.state.events
    bus.emit("trial.status", {"trial_id": 1, "status": "running"})    # id 1
    bus.emit("trial.status", {"trial_id": 2, "status": "running"})    # id 2
    bus.emit("trial.status", {"trial_id": 1, "status": "completed"})  # id 3

    rows: list[dict] = []
    with client.stream("GET", "/api/events", params={"trial_id": 1}) as resp:
        assert resp.status_code == 200
        heartbeats = 0
        fired = False
        for line in resp.iter_lines():
            if line.startswith("data:"):
                rows.append(json.loads(line[len("data: "):]))
            elif line == ": heartbeat":
                heartbeats += 1
                if not fired:
                    fired = True
                    bus.emit("trial.status", {"trial_id": 2, "status": "completed"})
                if heartbeats >= 3:
                    break
    assert [row["trial_id"] for row in rows] == [1, 1]