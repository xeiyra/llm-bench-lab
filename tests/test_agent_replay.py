"""Agent replay module (plan-simple-mode phase 3) against the fake server:
the score, what is sent, the conversation's size, drafts and failures. The fake
/tokenize counts whitespace words, so "tokens" below are words."""

from __future__ import annotations

from pathlib import Path

import pytest

from lbl.benchmarks import metric_value, step_seconds
from lbl.benchmarks.agent_replay import _source_files, _source_text
from lbl.db import connect
from lbl.db.repo import list_measurements
from m2_support import make_runner, read_requests, run_trial_sync, seed_env

# Four turns: a long uncached first prompt, then three short ones.
TURNS = [
    {"prompt_n": 4000, "prompt_ms": 10000.0, "predicted_n": 700, "predicted_ms": 14000.0},
    {"prompt_n": 600, "prompt_ms": 1000.0, "predicted_n": 200, "predicted_ms": 5000.0},
    {"prompt_n": 700, "prompt_ms": 1500.0, "predicted_n": 300, "predicted_ms": 6000.0},
    {"prompt_n": 700, "prompt_ms": 1500.0, "predicted_n": 300, "predicted_ms": 5000.0},
]
# Totals: 6000 prompt tokens in 14 s, 1500 output tokens in 30 s.
EXPECTED_PP = 6000 / 14.0
EXPECTED_TG = 1500 / 30.0


def _run(tmp_path, script=None, **trial_config):
    env = seed_env(tmp_path, modules=["agent_replay"],
                   server_script={"timings_list": TURNS} if script is None else script,
                   trial_config={"n_ctx": 12000, **trial_config})
    result, _ = run_trial_sync(make_runner(env["config"]), env["trial_id"])
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        rows = list_measurements(conn, env["trial_id"])
    finally:
        conn.close()
    requests = read_requests(env)
    chats = [r["body"] for r in requests if r["path"] == "/v1/chat/completions"]
    return result, {row["metric"]: row for row in rows}, rows, chats


def _words(message) -> int:
    return len(message["content"].split())


def test_score_comes_from_totals_over_all_turns(tmp_path):
    result, by_metric, rows, _ = _run(tmp_path)
    assert result.status == "completed", result.failure_excerpt
    assert by_metric["pp_tps"]["median"] == pytest.approx(EXPECTED_PP)
    assert by_metric["tg_tps"]["median"] == pytest.approx(EXPECTED_TG)
    assert metric_value(rows, "step_s") == pytest.approx(
        step_seconds(EXPECTED_PP, EXPECTED_TG))
    assert by_metric["ttft_ms"]["n"] == 1
    assert "draft_accept_rate" not in by_metric  # the server did not draft
    turns = by_metric["step_s"]["tags"]["turns"]
    assert [turn["prompt_n"] for turn in turns[0]] == [4000, 600, 700, 700]


def test_requests_grow_with_the_previous_answer(tmp_path):
    result, by_metric, _, chats = _run(tmp_path)
    assert result.status == "completed", result.failure_excerpt
    assert [len(body["messages"]) for body in chats] == [1, 3, 5, 7]
    for body in chats:
        # no ignore_eos, and no seed: repeats have to show how much the speed varies
        assert set(body) == {"messages", "max_tokens", "thinking_budget_tokens", "stream"}
        assert (body["max_tokens"], body["stream"]) == (1200, True)
        # Room for code is left in every answer: thinking alone misjudges drafting.
        assert body["thinking_budget_tokens"] == 900
    for earlier, later in zip(chats, chats[1:]):
        assert later["messages"][:len(earlier["messages"])] == earlier["messages"]
        assert later["messages"][-2] == {"role": "assistant", "content": "here is the change",
                                         "reasoning_content": "thinking it over"}
        assert 400 <= _words(later["messages"][-1]) <= 600  # about 500 new tokens
    first = chats[0]["messages"][0]
    assert first["content"].startswith("Session 1.\n")
    assert 3920 <= _words(first) <= 4000  # n_ctx 12000 minus 8000, within 2%
    assert by_metric["step_s"]["context_depth"] == _words(first)


def test_repetitions_and_configured_sampling(tmp_path):
    result, by_metric, _, chats = _run(tmp_path, repetitions=2, temperature=0.7, top_k=20)
    assert result.status == "completed", result.failure_excerpt
    assert len(chats) == 8 and by_metric["step_s"]["n"] == 2
    assert all(body["temperature"] == 0.7 and body["top_k"] == 20 for body in chats)
    one, two = (chats[i]["messages"][0]["content"].split("\n", 1) for i in (0, 4))
    assert (one[0], two[0]) == ("Session 1.", "Session 2.")  # no shared prompt cache
    assert one[1] == two[1]  # the same text every time


def test_long_context_uses_the_full_first_prompt(tmp_path):
    result, _, _, chats = _run(tmp_path, n_ctx=204800)
    assert result.status == "completed", result.failure_excerpt
    assert 0.98 * 98000 <= _words(chats[0]["messages"][0]) <= 98000


@pytest.mark.parametrize("trial_config", [{"n_ctx": 8000}, {"n_ctx": 16000, "parallel": 2}])
def test_context_too_small_fails_before_any_chat(tmp_path, trial_config):
    result, _, rows, chats = _run(tmp_path, **trial_config)
    assert (result.status, result.failure_reason) == ("failed", "other")
    assert "context too small" in result.failure_excerpt
    assert not rows and not chats


def test_drafts_are_reported_as_an_accept_rate(tmp_path):
    turns = [dict(turn, draft_n=100, draft_n_accepted=60) for turn in TURNS]
    turns[1] = TURNS[1]  # one turn without drafting does not count against the rate
    result, by_metric, _, _ = _run(tmp_path, {"timings_list": turns})
    assert result.status == "completed", result.failure_excerpt
    assert by_metric["draft_accept_rate"]["median"] == pytest.approx(0.6)


@pytest.mark.parametrize("script, excerpt", [
    ({"timings_list": TURNS, "errors": {"every_n": 2, "status": 500}},
     "HTTP 500"),
    ({"chat_stream_error": "out of context"}, "out of context"),
    ({"timings": {"predicted_n": 12}}, "too short"),  # 48 tokens in total
    ({"timings_list": TURNS, "chat_answer": {"reasoning_content": "still thinking"}},
     "only thought"),
])
def test_failures_give_no_speed(tmp_path, script, excerpt):
    result, _, rows, _ = _run(tmp_path, script)
    assert (result.status, result.failure_reason) == ("failed", "other")
    assert excerpt in result.failure_excerpt
    assert not rows


def test_source_text_is_stable_and_repeats_under_new_names():
    files = _source_files()
    names = [name for name, _ in files]
    assert names == sorted(names)
    assert "lbl/benchmarks/agent_replay.py" in names
    assert not any("vendor" in name or "__pycache__" in name for name in names)
    text = _source_text([("lbl/a.py", "x = 1"), ("lbl/b.py", "y = 2")], 80)
    assert len(text) >= 80
    assert "=== lbl/a.py ===" in text and "=== copy2/lbl/a.py ===" in text
