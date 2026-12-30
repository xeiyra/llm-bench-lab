"""Agent replay module (SPEC §5.5/§5.7, plan-simple-mode phase 3, D1/D2).

One invented coding conversation through ``/v1/chat/completions``: a long first
prompt made of this package's own source files, then short follow-ups, each
carrying the assistant's real previous answer so the server's prompt cache is
used as in a coding agent's session. No ``ignore_eos``, and no sampling fields
unless the config sets them, so the server's command-line sampling applies.

Every answer has to reach its code. Guessing ahead (MTP and other drafts) is slow
on thinking and fast on code, above all where an edit repeats existing code, so a
conversation of only thinking gives the wrong advice about it. Thinking is
therefore cut at three quarters of the answer, about its share in real sessions;
a model that does not think writes code all the way. No ``seed`` either: how many
drafts are accepted depends on the text, and a fixed seed gives every repeat the
same text, which hides how much the speed really varies.

The reply fields were verified against the llama.cpp source at commit 3bc92c891:
streamed deltas are ``content``, ``reasoning_content`` and ``tool_calls``
(server-chat.cpp; tool calls need ``tools`` in the request, which is not sent),
``thinking_budget_tokens`` ends the thinking part (server-common.cpp),
the last chunk carries ``timings`` with ``draft_n``/``draft_n_accepted`` only
when the server drafted (server-common.cpp), and an error during a stream is a
``data: {"error": ...}`` event (server-context.cpp).

Metrics (SPEC §6): ``pp_tps``/``tg_tps`` from token and millisecond totals over
all turns (``prompt_n`` counts only uncached tokens), ``ttft_ms`` of the first
request, ``step_s`` (the score) and ``draft_accept_rate``.
"""

from __future__ import annotations

import json
import time
from importlib import resources
from typing import Any

import httpx

from . import ModuleOutcome, measurement_row, step_seconds
from .server_latency import _derive_timings

MODULE = "agent_replay"

# SPEC §5.7: the first prompt is this long, or the context minus the reserve.
FIRST_PROMPT_TOKENS = 98_000
CONTEXT_RESERVE_TOKENS = 8_000  # room for the follow-ups and all answers
MIN_FIRST_PROMPT_TOKENS = 1_000
FOLLOW_UP_TOKENS = 500
MAX_ANSWER_TOKENS = 1_200
MAX_THINKING_TOKENS = 900
MIN_OUTPUT_TOKENS = 50  # over the whole conversation; less gives no usable speed
REPETITIONS = 1
# Reading the first prompt takes a long time on a slow computer.
REQUEST_TIMEOUT_S = 3600.0
MAX_TOKENIZE_ATTEMPTS = 5

# Sampling keys passed on only when the config sets them.
SAMPLING_KEYS = ("temperature", "top_k", "top_p", "min_p")
TIMING_KEYS = ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms")
TURN_KEYS = TIMING_KEYS + ("cache_n", "draft_n", "draft_n_accepted")
SOURCE_SUFFIXES = (".py", ".html", ".sql", ".css", ".json")

INTRO = ("You are a coding agent working on this project, a local benchmark lab for "
         "llama.cpp. Its source files follow. Read them, then do the task at the end.\n\n")
TASK = ("\nTask: when a benchmark trial fails, the user should see why in one plain "
        "sentence. Write the Python module that turns a failure reason and its excerpt "
        "into that sentence. Reply with the complete code only.\n")
# New code and edits by turns; an edit repeats most of what it was given.
FOLLOW_UPS = (
    "Next, an edit. Add type hints and a short docstring wherever they are missing in the "
    "code below, and change nothing else. Reply with the complete new version of it, code "
    "only:\n\n",
    "Now write pytest tests for the module from your first answer. Reply with the complete "
    "test file only. More of the project, for its style:\n\n",
    "One more edit. Rename every variable that has a one-letter name in the code below, and "
    "change nothing else. Reply with the complete new version of it, code only:\n\n",
)


class ConversationError(Exception):
    """The conversation could not be built or did not give a usable measurement."""


def _source_files() -> list[tuple[str, str]]:
    """This package's source files as (relative name, text), in a fixed order."""
    found: list[tuple[str, str]] = []

    def walk(folder: Any, prefix: str) -> None:
        for entry in folder.iterdir():
            if entry.is_dir():
                if entry.name not in ("__pycache__", "vendor"):
                    walk(entry, f"{prefix}{entry.name}/")
            elif entry.name.endswith(SOURCE_SUFFIXES):
                found.append((prefix + entry.name, entry.read_text(encoding="utf-8")))

    walk(resources.files("lbl"), "lbl/")
    return sorted(found)


def _source_text(files: list[tuple[str, str]], length: int) -> str:
    """The files one after another, at least ``length`` characters. When the
    package is too small they repeat under new names."""
    parts: list[str] = []
    size, copy = 0, 1
    while size < length:
        for name, body in files:
            label = name if copy == 1 else f"copy{copy}/{name}"
            parts.append(f"=== {label} ===\n{body}\n")
            size += len(parts[-1])
        copy += 1
    return "".join(parts)


async def _first_prompt(client: httpx.AsyncClient, base_url: str,
                        files: list[tuple[str, str]], session: int,
                        target: int) -> tuple[str, int, int]:
    """``(prompt, end, tokens)``: a prompt of ``target`` tokens or up to 2%
    under it, checked with ``/tokenize``. ``end`` is where the source text was
    cut; the follow-ups quote what comes after. The session line comes first so
    that one repetition cannot hit the prompt cache of another."""
    head = f"Session {session}.\n\n{INTRO}"
    aim = int(target * 0.99)
    length = aim * 4  # first guess: about four characters per token
    for _ in range(MAX_TOKENIZE_ATTEMPTS):
        source = _source_text(files, length)
        end = source.rfind("\n", 0, length) + 1 or length
        prompt = head + source[:end] + TASK
        response = await client.post(f"{base_url}/tokenize", json={"content": prompt},
                                     timeout=REQUEST_TIMEOUT_S)
        response.raise_for_status()
        count = len(response.json().get("tokens") or [])
        if target * 0.98 <= count <= target:
            return prompt, end, count
        length = max(1, len(prompt) * aim // max(count, 1) - len(head) - len(TASK))
    raise ConversationError(
        f"could not size the first prompt to {target} tokens: /tokenize last reported {count}")


async def _ask(client: httpx.AsyncClient, base_url: str, body: dict[str, Any]
               ) -> tuple[dict[str, str], dict[str, Any], float]:
    """One streamed chat request -> ``(answer message, timings, ttft_ms)``."""
    content: list[str] = []
    reasoning: list[str] = []
    timings: dict[str, Any] = {}
    ttft_ms: float | None = None
    started = time.perf_counter()
    async with client.stream("POST", f"{base_url}/v1/chat/completions", json=body,
                             timeout=REQUEST_TIMEOUT_S) as response:
        if response.is_error:
            await response.aread()
            raise ConversationError(f"chat request failed with HTTP {response.status_code}: "
                                    f"{response.text[:500]}")
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            try:
                event = json.loads(line[len("data:"):].strip())
            except json.JSONDecodeError:
                continue  # "[DONE]" or a malformed event
            if not isinstance(event, dict):
                continue
            if event.get("error"):
                raise ConversationError(f"server error: {json.dumps(event['error'])[:500]}")
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - started) * 1000.0
            if isinstance(event.get("timings"), dict):
                timings = event["timings"]
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                content.append(delta.get("content") or "")
                reasoning.append(delta.get("reasoning_content") or "")
    if not all(isinstance(timings.get(key), (int, float)) for key in TIMING_KEYS):
        raise ConversationError(f"chat reply ended without complete timings: {timings}")
    answer = {"role": "assistant", "content": "".join(content)}
    if any(reasoning):
        answer["reasoning_content"] = "".join(reasoning)
    return answer, timings, ttft_ms


async def _converse(client: httpx.AsyncClient, base_url: str, files: list[tuple[str, str]],
                    session: int, target: int, sampling: dict[str, Any]
                    ) -> tuple[int, float, list[dict[str, Any]]]:
    """One whole conversation -> ``(first prompt tokens, its ttft_ms, turns)``."""
    prompt, end, tokens = await _first_prompt(client, base_url, files, session, target)
    follow_up_chars = FOLLOW_UP_TOKENS * len(prompt) // tokens
    source = _source_text(files, end + len(FOLLOW_UPS) * follow_up_chars)
    messages = [{"role": "user", "content": prompt}]
    turns: list[dict[str, Any]] = []
    first_ttft = 0.0
    answer: dict[str, str] = {}
    wrote_code = False
    for turn in range(1 + len(FOLLOW_UPS)):
        if turn:
            text = FOLLOW_UPS[turn - 1]
            take = max(0, follow_up_chars - len(text))
            messages += [answer, {"role": "user", "content": text + source[end:end + take]}]
            end += take
        answer, timings, ttft_ms = await _ask(client, base_url, {
            "messages": messages, "max_tokens": MAX_ANSWER_TOKENS,
            "thinking_budget_tokens": MAX_THINKING_TOKENS, "stream": True, **sampling})
        wrote_code = wrote_code or bool(answer["content"].strip())
        if not turn:
            first_ttft = ttft_ms
        turns.append({key: timings[key] for key in TURN_KEYS if key in timings})
    output = sum(turn["predicted_n"] for turn in turns)
    if output < MIN_OUTPUT_TOKENS:
        raise ConversationError(
            f"the answers are too short to measure: {output} output tokens in "
            f"{len(turns)} turns (at least {MIN_OUTPUT_TOKENS} needed); last answer: "
            f"{answer['content'][:200]!r}")
    if not wrote_code:
        raise ConversationError(
            "the model only thought and never wrote an answer, so its speed on code is "
            "unknown; this llama.cpp build may be too old to limit thinking per request")
    return tokens, first_ttft, turns


async def run(client: httpx.AsyncClient, port: int, config: dict[str, Any]) -> ModuleOutcome:
    """Measure the conversation. Failures classify as ``other`` with an excerpt."""
    base_url = f"http://127.0.0.1:{port}"
    target = FIRST_PROMPT_TOKENS
    n_ctx = int(config.get("n_ctx") or 0)
    if n_ctx:
        slot = n_ctx // max(1, int(config.get("parallel") or 1))
        target = min(target, slot - CONTEXT_RESERVE_TOKENS)
        if target < MIN_FIRST_PROMPT_TOKENS:
            return ModuleOutcome(failure_reason="other", failure_excerpt=(
                f"context too small for the conversation: {slot} tokens per slot, at least "
                f"{MIN_FIRST_PROMPT_TOKENS + CONTEXT_RESERVE_TOKENS} needed"))
    sampling = {key: config[key] for key in SAMPLING_KEYS if config.get(key) is not None}
    samples: dict[str, list[float | None]] = {
        key: [] for key in ("ttft_ms", "pp_tps", "tg_tps", "step_s", "draft_accept_rate")}
    all_turns: list[list[dict[str, Any]]] = []
    depth = None
    try:
        files = _source_files()
        for rep in range(int(config.get("repetitions") or REPETITIONS)):
            tokens, ttft_ms, turns = await _converse(client, base_url, files, rep + 1,
                                                     target, sampling)
            depth = depth or tokens
            total = {key: sum(turn.get(key, 0) for turn in turns) for key in TURN_KEYS}
            pp, tg, _ = _derive_timings(total)
            samples["ttft_ms"].append(ttft_ms)
            samples["pp_tps"].append(pp)
            samples["tg_tps"].append(tg)
            samples["step_s"].append(step_seconds(pp, tg))
            samples["draft_accept_rate"].append(
                total["draft_n_accepted"] / total["draft_n"] if total["draft_n"] else None)
            all_turns.append(turns)
    except ConversationError as exc:
        return ModuleOutcome(failure_reason="other", failure_excerpt=str(exc))
    except httpx.HTTPError as exc:
        return ModuleOutcome(failure_reason="other",
                             failure_excerpt=f"agent replay request failed: {exc!r}")
    units = {"ttft_ms": "ms", "pp_tps": "tok/s", "tg_tps": "tok/s", "step_s": "s",
             "draft_accept_rate": "ratio"}
    rows = [measurement_row(module=MODULE, metric=metric, context_depth=depth,
                            concurrency=None, unit=unit, samples_source="raw",
                            samples=samples[metric],
                            tags={"turns": all_turns} if metric == "step_s" else None)
            for metric, unit in units.items()]
    return ModuleOutcome(measurements=[row for row in rows if row is not None])
