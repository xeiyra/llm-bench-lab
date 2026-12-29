"""Bearer-auth tests (audit D1, SPEC §9.1): loopback binds stay auth-free even
when a token is set; external binds enforce ``Authorization: Bearer
<LBL_API_TOKEN>`` uniformly across API, UI, the SSE endpoint and the recovery
hook, and refuse to start without a token (fail-fast); the SSE stream still
streams with a valid bearer. Browser caveat (documented, not solved — D1-a
scope): browsers do not send Authorization on navigation, so browser use of
/ui from an external bind needs a reverse proxy injecting the header."""

import pytest
from fastapi.testclient import TestClient

from lbl.config import Config
from lbl.main import AuthMisconfigured, create_app

TOKEN = "t0k3n"
BEARER = {"Authorization": f"Bearer {TOKEN}"}


def make_client(tmp_path, **overrides):
    return TestClient(create_app(Config(data_dir=tmp_path, **overrides)))


# ---------------------------------------------------------------- loopback

def test_loopback_bind_needs_no_token(tmp_path):
    """The default posture: 127.0.0.1 serves API and UI without any auth."""
    client = make_client(tmp_path, bind_host="127.0.0.1")
    assert client.get("/api/system/status").status_code == 200
    assert client.get("/ui").status_code == 200


def test_loopback_bind_with_token_still_open(tmp_path):
    """Loopback ignores a set token — no enforcement at all (SPEC 9.1)."""
    client = make_client(tmp_path, bind_host="127.0.0.1", api_token=TOKEN)
    assert client.get("/api/system/status").status_code == 200
    assert client.get("/ui").status_code == 200


# ---------------------------------------------------------- external bind

def test_external_bind_valid_bearer_passes(tmp_path):
    """Non-loopback + correct bearer -> 200 on API and UI; the scheme is
    case-insensitive (RFC 7235), the token itself is not."""
    client = make_client(tmp_path, bind_host="0.0.0.0", api_token=TOKEN)
    assert client.get("/api/system/status", headers=BEARER).status_code == 200
    assert client.get("/ui", headers=BEARER).status_code == 200
    assert client.get("/api/system/status",
                      headers={"Authorization": f"bearer {TOKEN}"}).status_code == 200


def test_external_bind_missing_bearer_401(tmp_path):
    client = make_client(tmp_path, bind_host="0.0.0.0", api_token=TOKEN)
    assert client.get("/api/system/status").status_code == 401


def test_external_bind_wrong_bearer_401(tmp_path):
    """Wrong token, wrong scheme, and a bare token (no scheme) all 401."""
    client = make_client(tmp_path, bind_host="0.0.0.0", api_token=TOKEN)
    assert client.get("/api/system/status",
                      headers={"Authorization": "Bearer wr0ng"}).status_code == 401
    assert client.get("/api/system/status",
                      headers={"Authorization": f"Basic {TOKEN}"}).status_code == 401
    assert client.get("/api/system/status",
                      headers={"Authorization": TOKEN}).status_code == 401


def test_external_bind_uniform_coverage(tmp_path):
    """D1-a names every surface: UI, SSE and the recovery hook each 401
    without a bearer on a non-loopback bind; recovery passes with one."""
    client = make_client(tmp_path, bind_host="0.0.0.0", api_token=TOKEN)
    assert client.get("/ui").status_code == 401
    assert client.get("/api/events").status_code == 401
    assert client.post("/api/system/recovery").status_code == 401
    assert client.post("/api/system/recovery", headers=BEARER).status_code == 200


def test_external_bind_sse_streams_with_bearer(tmp_path):
    """Auth does not break the SSE stream: a replayed event arrives over a
    streaming request carrying the valid bearer (no buffering wrapper)."""
    client = make_client(tmp_path, bind_host="0.0.0.0", api_token=TOKEN)
    client.app.state.events.emit("tick", {"n": 1})
    with client.stream("GET", "/api/events", headers=BEARER) as resp:
        assert resp.status_code == 200
        line = next(resp.iter_lines())
    assert line == "id: 1"


def test_external_bind_without_token_refuses_startup(tmp_path):
    """Fail-fast (D1): non-loopback with unset/empty/whitespace token ->
    create_app refuses loudly (AuthMisconfigured), never a silent start."""
    for token in (None, "", "   "):
        with pytest.raises(AuthMisconfigured, match="LBL_API_TOKEN"):
            create_app(Config(data_dir=tmp_path / "data", bind_host="0.0.0.0",
                              api_token=token))
