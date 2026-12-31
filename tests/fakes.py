"""Test fakes (plan-m1 deliverable 8): synthesized GGUF v3 files and stub
llama.cpp binaries. Nothing here touches real model bytes — synthesized GGUFs
are a few KB and stubs are shell scripts echoing captured fixture text.
"""

from __future__ import annotations

import hashlib
import io
import os
import struct
import sys
import zipfile
from pathlib import Path
from string import Template

from lbl.benchmarks.server_latency import WARMUP_PROMPT
from lbl.core import hostos


def write_program(path: Path, source: str) -> Path:
    """A script that can be started like the program it stands in for. Windows
    does not read "#!", so there it is packed behind the small launcher pip
    uses for commands, as ``<path>.exe``."""
    path = path.with_name(hostos.program_file(path.name))
    if not hostos.IS_WINDOWS:
        path.write_text(source, encoding="utf-8")
        path.chmod(0o755)
        return path
    import distlib

    launcher = (Path(distlib.__file__).parent / "t64.exe").read_bytes()
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as archive:
        archive.writestr("__main__.py", source)
    path.write_bytes(launcher + f'#!"{sys.executable}"\r\n'.encode() + packed.getvalue())
    return path


def _baked(path: Path | None) -> str:
    """A path as it can stand in the source of a stand-in program."""
    return path.as_posix() if path else ""

# ---------------------------------------------------------------- GGUF writer

def _pack_str(text: str) -> bytes:
    data = text.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _pack_scalar(value) -> tuple[int, bytes]:
    if isinstance(value, bool):
        return 7, struct.pack("<B", int(value))
    if isinstance(value, int):
        if 0 <= value <= 0xFFFFFFFF:
            return 4, struct.pack("<I", value)
        if -(2**31) <= value < 0:
            return 5, struct.pack("<i", value)
        return 10, struct.pack("<Q", value)
    if isinstance(value, float):
        return 6, struct.pack("<f", value)
    if isinstance(value, str):
        return 8, _pack_str(value)
    raise TypeError(f"unsupported scalar {value!r}")


def _pack_value(value) -> tuple[int, bytes]:
    if isinstance(value, list):
        items = [_pack_scalar(item) for item in value]
        elem_types = {vtype for vtype, _ in items}
        if len(elem_types) > 1:
            raise TypeError("mixed-type lists are not synthesized")
        elem_type = items[0][0] if items else 4
        blob = struct.pack("<I", elem_type) + struct.pack("<Q", len(items))
        blob += b"".join(data for _, data in items)
        return 9, blob
    return _pack_scalar(value)


def write_gguf(path: str | Path, meta: dict, tensors: list[tuple], *,
               version: int = 3, alignment: int = 32) -> Path:
    """Write a tiny valid GGUF file. ``tensors``: [(name, dims, type_id, data)]."""
    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<I", version)
    header += struct.pack("<Q", len(tensors))
    header += struct.pack("<Q", len(meta))
    for key, value in meta.items():
        header += _pack_str(key)
        vtype, data = _pack_value(value)
        header += struct.pack("<I", vtype)
        header += data

    infos = bytearray()
    cursor = 0
    for name, dims, type_id, data in tensors:
        infos += _pack_str(name)
        infos += struct.pack("<I", len(dims))
        for dim in dims:
            infos += struct.pack("<Q", dim)
        infos += struct.pack("<I", type_id)
        infos += struct.pack("<Q", cursor)
        cursor += len(data)
    header += infos
    # Padding must align the DATA section: computed after the tensor infos,
    # which is exactly where the reader's parser stops (lbl.gguf.read_gguf).
    data_start = (len(header) + alignment - 1) // alignment * alignment
    header += b"\0" * (data_start - len(header))

    path = Path(path)
    path.write_bytes(bytes(header) + b"".join(t[3] for t in tensors))
    return path


# ------------------------------------------------- synthesized model contents

SHARD_META = {
    "general.architecture": "testarch",
    "general.type": "model",
    "testarch.block_count": 2,
    "testarch.expert_count": 8,
    "testarch.expert_used_count": 2,
    "testarch.context_length": 4096,
    "testarch.attention.head_count_kv": 2,
    "testarch.attention.key_length": 128,
    "testarch.attention.value_length": 128,
    "testarch.ple.ngram_size": 3,
    "split.count": 2,
    "split.no": 0,
}
SHARD_TENSORS = [
    ("token_embd.weight", [256, 100], 0, b"\0" * (256 * 100 * 4)),
    ("blk.0.attn_q.weight", [256, 256], 14, b"\1" * 1024),
    ("blk.0.ffn_up_exps.weight", [512, 256], 14, b"\2" * 512),
    ("blk.1.ffn_gate_exps.weight", [512, 256], 14, b"\3" * 512),
]
MMPROJ_META = {
    "general.architecture": "clip",
    "general.type": "mmproj",
    "clip.projector_type": "mlp",
    "clip.vision.block_count": 1,
}
MMPROJ_TENSORS = [("v.blk.0.attn_q.weight", [64, 64], 0, b"\0" * (64 * 64 * 4))]
NGRAM_META = {"split.count": 2, "split.no": 1, "split.tensors.count": 4}
NGRAM_TENSORS = [("per_layer_token_embd.weight", [8, 16], 0, b"\0" * 512)]


def make_synthetic_model_dir(dir_path: str | Path, *, with_sums: bool = True) -> Path:
    """Model dir: weight shard + ``-00002-of-00002`` symlink to an n-gram table
    + mmproj, optionally with a matching SHA256SUMS."""
    dir_path = Path(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)
    write_gguf(dir_path / "m-00001-of-00002.gguf", SHARD_META, SHARD_TENSORS)
    ngram_dir = dir_path / "ngram"
    ngram_dir.mkdir(exist_ok=True)
    write_gguf(ngram_dir / "table.gguf", NGRAM_META, NGRAM_TENSORS)
    try:
        os.symlink(ngram_dir / "table.gguf", dir_path / "m-00002-of-00002.gguf")
    except OSError:
        if not hostos.IS_WINDOWS:
            raise
        # Windows allows links only to administrators and in developer mode;
        # the tests about the link itself are skipped then (conftest.py).
    write_gguf(dir_path / "mmproj.gguf", MMPROJ_META, MMPROJ_TENSORS)
    if with_sums:
        lines = []
        for rel in ("m-00001-of-00002.gguf", "ngram/table.gguf", "mmproj.gguf"):
            digest = hashlib.sha256((dir_path / rel).read_bytes()).hexdigest()
            lines.append(f"{digest}  {rel}")
        (dir_path / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return dir_path


# ------------------------------------------------------------- stub binaries

CPU_MODEL = "AMD Ryzen 5 7600 6-Core Processor"

VERSION_OK_TEXT = (
    "ggml_cuda_init: found 2 ROCm devices (Total VRAM: 31961 MiB):\n"
    "version: 1.2.0-dev (build 13385, commit 451ada150)\n"
)
VERSION_UNSUPPORTED_TEXT = (
    "usage: ./llama-bench [options]\n"
    "\n"
    "options:\n"
    "  -h, --help\n"
    "ggml_cuda_init: found 2 ROCm devices (Total VRAM: 31961 MiB):\n"
    "error: invalid parameter for argument: --version\n"
)
SERVER_HELP_TEXT = (
    "-fit,  --fit [on|off]\n"
    "-fitt, --fit-target MiB0,MiB1\n"
    "--moe-cache-mib N\n"
    "--reasoning-budget N\n"
)
BENCH_HELP_TEXT = "-fitt, --fit-target <MiB>\n-lzm, --lazy-mode <on|auto|off>\n"
PPL_HELP_TEXT = "-fit, --fit [on|off]\n-fitt, --fit-target MiB\n"
DEVICE_TABLE_TEXT = (
    "Available devices:\n"
    "  ROCm0: AMD Radeon RX 6950 XT (16368 MiB, 16336 MiB free)\n"
    "  ROCm1: AMD Ryzen 5 7600 6-Core Processor (15593 MiB, 15585 MiB free)\n"
    "  Vulkan0: AMD Radeon RX 6950 XT (RADV NAVI21) (16384 MiB, 165 MiB free)\n"
    "  Vulkan1: AMD Ryzen 5 7600 6-Core Processor (RADV RAPHAEL_MENDOCINO) (16105 MiB, 16071 MiB free)\n"
    "  BLAS: OpenBLAS (0 MiB, 0 MiB free)\n"
    "\n"
    "ggml_vulkan: 0 = AMD Radeon RX 6950 XT (RADV NAVI21) (radv) | uma: 0 | rebar: 0\n"
    "ggml_vulkan: 1 = AMD Ryzen 5 7600 6-Core Processor (RADV RAPHAEL_MENDOCINO) (radv) | uma: 1 | rebar: 1\n"
)

_STUB_TOOL = """#!/bin/sh
# stub llama.cpp binary: echoes captured fixture text, never loads a model
case "$1" in
  --version)
    cat <<'EOF_V' >&2
{version_text}EOF_V
    exit {version_exit}
    ;;
  --help)
    cat <<'EOF_H'
{help_text}EOF_H
    exit 0
    ;;
  --list-devices)
    cat <<'EOF_D'
{devices_text}EOF_D
    exit 0
    ;;
esac
exit 1
"""


# The same three answers for Windows, which cannot start a shell script.
_STUB_TOOL_PY = """import sys
ANSWERS = {{
    "--version": (sys.stderr, {version_text!r}, {version_exit}),
    "--help": (sys.stdout, {help_text!r}, 0),
    "--list-devices": (sys.stdout, {devices_text!r}, 0),
}}
stream, text, code = ANSWERS.get((sys.argv[1:] or [""])[0], (sys.stdout, "", 1))
stream.write(text)
sys.exit(code)
"""


def make_stub_tool(path: Path, *, version_text: str = VERSION_OK_TEXT,
                   version_exit: int = 0, help_text: str = SERVER_HELP_TEXT,
                   devices_text: str = DEVICE_TABLE_TEXT) -> Path:
    template = _STUB_TOOL_PY if hostos.IS_WINDOWS else _STUB_TOOL
    return write_program(path, template.format(
        version_text=version_text,
        version_exit=version_exit,
        help_text=help_text,
        devices_text=devices_text,
    ))


def make_stub_build(root: str | Path, *, layout: str = "bin",
                    libs: tuple[str, ...] = ("libggml-hip.so",),
                    version_supported: bool = True,
                    server_version_supported: bool | None = None) -> Path:
    """A build dir with stub llama-server/llama-bench/llama-perplexity.

    ``server_version_supported`` overrides llama-server --version alone;
    None follows ``version_supported``. Old builds (plan-m1 fix): bench
    exits 1 printing help while the server still reports the version."""
    root = Path(root)
    bin_dir = root / "bin" if layout == "bin" else root
    bin_dir.mkdir(parents=True, exist_ok=True)
    if server_version_supported is None:
        server_version_supported = version_supported
    for tool, help_text in (
        ("llama-server", SERVER_HELP_TEXT),
        ("llama-bench", BENCH_HELP_TEXT),
        ("llama-perplexity", PPL_HELP_TEXT),
    ):
        supported = server_version_supported if tool == "llama-server" else version_supported
        make_stub_tool(
            bin_dir / tool,
            version_text=VERSION_OK_TEXT if supported else VERSION_UNSUPPORTED_TEXT,
            version_exit=0 if supported else 1,
            help_text=help_text,
        )
    for lib in libs:
        (bin_dir / lib).write_text("")
    return root

# ------------------------------------------------- fake runnable binaries (M2)
#
# Scripted Python fakes (plan-m2 decisions): the scenario and the invocation-log
# path are BAKED at creation (the runner's exec env is an allowlist, so LBL_*
# vars cannot reach children; ``LBL_FAKE_SCENARIO`` only overrides when a test
# invokes the fake directly). Each invocation appends its argv as one JSON line
# to the baked invocation log. Nothing loads a model or does GPU compute —
# SPEC 0.4 allows only these fakes plus read-only --version/--help/--list-devices.

FAKE_DEVICES_TEXT = (
    "Available devices:\n"
    "  ROCm0: AMD Radeon RX 6950 XT (16368 MiB, 16336 MiB free)\n"
    "  ROCm1: AMD Ryzen 5 7600 6-Core Processor (15593 MiB, 15585 MiB free)\n"
    "\n"
)

# bench scenarios: ok (JSONL rows), oom, bad_flag, crash, empty
_FAKE_BENCH_TEMPLATE = Template(
    '''#!/usr/bin/env python3
"""Fake llama-bench (plan-m2): scripted scenarios; never loads a model."""
import itertools
import json
import os
import sys
import time

INVOCATION_LOG = "$INVOCATION_LOG"
SCENARIO = os.environ.get("LBL_FAKE_SCENARIO") or "$SCENARIO"
VERSION_TEXT = """$VERSION_TEXT"""
HELP_TEXT = """$HELP_TEXT"""
DEVICES_TEXT = """$DEVICES_TEXT"""
VERSION_EXIT = $VERSION_EXIT

ATTR_FLAGS = {
    "-ngl": "n_gpu_layers", "--gpu-layers": "n_gpu_layers",
    "--n-gpu-layers": "n_gpu_layers",
    "--n-cpu-moe": "n_cpu_moe", "-ncmoe": "n_cpu_moe",
    "-b": "n_batch", "--batch-size": "n_batch",
    "-ub": "n_ubatch", "--ubatch-size": "n_ubatch",
    "-t": "n_threads", "--threads": "n_threads",
    "-ctk": "type_k", "--cache-type-k": "type_k",
    "-ctv": "type_v", "--cache-type-v": "type_v",
    "-sm": "split_mode", "--split-mode": "split_mode",
    "-fa": "flash_attn", "--flash-attn": "flash_attn",
    "-lm": "load_mode", "--load-mode": "load_mode",
    "-lzm": "lazy_mode", "--lazy-mode": "lazy_mode",
    "--repack": "repack",
    "-dev": "devices", "--device": "devices",
    "-ts": "tensor_split", "--tensor-split": "tensor_split",
    "-fitt": "fit_target", "--fit-target": "fit_target",
}


def log_invocation(argv):
    if INVOCATION_LOG:
        with open(INVOCATION_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(argv) + "\\n")


def main(argv):
    log_invocation(argv)
    if not argv or argv[0] == "--help":
        sys.stdout.write(HELP_TEXT)
        return 0
    if argv[0] == "--version":
        sys.stderr.write(VERSION_TEXT)
        return VERSION_EXIT
    if argv[0] == "--list-devices":
        sys.stdout.write(DEVICES_TEXT)
        return 0
    depths = [0, 4096, 16384, 32768]
    n_prompt = n_gen = reps = None
    fields = {}
    i = 0
    while i < len(argv):
        token = argv[i]
        if token in ("-o", "-d", "-p", "-n", "-r", "-m"):
            if i + 1 >= len(argv):
                return 2
            value = argv[i + 1]
            if token == "-d":
                depths = [int(part) for part in value.split(",") if part]
            elif token == "-p":
                n_prompt = int(value)
            elif token == "-n":
                n_gen = int(value)
            elif token == "-r":
                reps = int(value)
            i += 2
            continue
        if token in ATTR_FLAGS:
            if i + 1 >= len(argv):
                return 2
            fields.setdefault(ATTR_FLAGS[token], []).extend(argv[i + 1].split(","))
            i += 2
            continue
        i += 1
    if SCENARIO == "slow":
        time.sleep(30)  # cancellation target: SIGTERM kills it, SIGKILL after grace
        return 0
    if SCENARIO == "oom":
        sys.stderr.write("ggml_cuda_hmalloc: failed to allocate 16384 MiB: out of memory\\n")
        return 1
    if SCENARIO == "bad_flag":
        sys.stderr.write("error: unknown argument: --frobnicate\\n")
        return 2
    if SCENARIO == "crash":
        sys.stderr.write("fake llama-bench: internal error\\n")
        return 139
    if SCENARIO == "empty":
        return 0
    n_prompt = 512 if n_prompt is None else n_prompt
    n_gen = 128 if n_gen is None else n_gen
    reps = 3 if reps is None else reps
    for combo in itertools.product(*fields.values()):
        row_fields = dict(zip(fields, combo))
        for depth in depths:
            sys.stdout.write(json.dumps({
                "n_prompt": n_prompt, "n_gen": 0, "n_depth": depth, "type": "p",
                "avg_ts": 100.0,
                "samples_ts": [round(100.0 + 0.1 * k, 2) for k in range(reps)],
                **row_fields}) + "\\n")
            sys.stdout.write(json.dumps({
                "n_prompt": 0, "n_gen": n_gen, "n_depth": depth, "type": "t",
                "avg_ts": 30.0,
                "samples_ts": [round(30.0 + 0.1 * k, 2) for k in range(reps)],
                **row_fields}) + "\\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
'''
)

# server scenarios: ready (healthy, clean SIGTERM exit), hang (ignores SIGTERM),
# oom_before_health, early_exit, never_ready (never binds; start-timeout path).
#
# M3 extensions (plan-m3 deliverable 4): POST /tokenize and POST /completion
# alongside /health (and /v1/chat/completions, see _handle_chat), driven by an optional per-request script file (re-read on
# every request, so tests write it before the trial runs) and a request-body
# capture log. Script keys (all optional): timings / timings_list (timings
# objects; the list is indexed by request count), tokenize_bias (/tokenize
# returns word count + bias, for the verification-loop test), first_chunk_delay_s
# / chunk_interval_s / chunks (streaming TTFT shape), request_delay_s
# (non-streaming), prefix_cache {enabled, cache_n, repeat_prompt_ms} (cache_n
# hit + reduced prompt_ms on a repeated prompt; ON by default, mirroring a real
# server with prompt caching), errors {every_n, status} (error injection; the
# warm-up probe is excluded). The warm-up prompt is shared with the runner via
# lbl.benchmarks.server_latency.WARMUP_PROMPT so both sides agree on one string.
_FAKE_SERVER_TEMPLATE = Template(
    '''#!/usr/bin/env python3
"""Fake llama-server (plan-m2/m3): scripted scenarios; never loads a model."""
import http.server
import json
import os
import signal
import sys
import threading
import time

INVOCATION_LOG = "$INVOCATION_LOG"
PIDFILE = "$PIDFILE"
SCRIPT_FILE = "$SCRIPT_FILE"
REQUEST_LOG = "$REQUEST_LOG"
WARMUP_PROMPT = "$WARMUP_PROMPT"
SCENARIO = os.environ.get("LBL_FAKE_SCENARIO") or "$SCENARIO"
VERSION_TEXT = """$VERSION_TEXT"""
HELP_TEXT = """$HELP_TEXT"""
DEVICES_TEXT = """$DEVICES_TEXT"""
VERSION_EXIT = $VERSION_EXIT

DEFAULT_TIMINGS = {"prompt_n": 8, "prompt_ms": 5.0, "predicted_n": 4,
                   "predicted_ms": 8.0, "cache_n": 0}

_lock = threading.Lock()
_seen_prompts = set()
_request_count = 0


def load_script():
    """Per-request script file (written by the test before the trial runs)."""
    if not SCRIPT_FILE:
        return {}
    try:
        with open(SCRIPT_FILE, encoding="utf-8") as fh:
            script = json.load(fh)
        return script if isinstance(script, dict) else {}
    except (OSError, ValueError):
        return {}


def log_request(path, body):
    if not REQUEST_LOG:
        return
    with _lock:
        with open(REQUEST_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"path": path, "body": body}) + "\\n")


def pick_timings(script, count):
    timings = dict(DEFAULT_TIMINGS)
    scripted = script.get("timings")
    if isinstance(scripted, dict):
        timings.update(scripted)
    script_list = script.get("timings_list")
    if isinstance(script_list, list) and script_list:
        entry = script_list[(max(count, 1) - 1) % len(script_list)]
        if isinstance(entry, dict):
            timings.update(entry)
    return timings


class ServerHandler(http.server.BaseHTTPRequestHandler):
    # HTTP/1.0: connection close delimits responses, so streamed SSE bodies
    # need no chunked framing and keep-alive races cannot arise.
    protocol_version = "HTTP/1.0"

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        script = load_script()
        length = int(self.headers.get("Content-Length") or 0)
        body = {}
        if length:
            try:
                parsed = json.loads(self.rfile.read(length))
                body = parsed if isinstance(parsed, dict) else {}
            except ValueError:
                body = {}
        if self.path == "/tokenize":
            self._handle_tokenize(script, body)
        elif self.path == "/completion":
            self._handle_completion(script, body)
        elif self.path == "/v1/chat/completions":
            self._handle_chat(script, body)
        else:
            self.send_response(404)
            self.end_headers()

    def _handle_tokenize(self, script, body):
        # Verified against llama.cpp 451ada150: POST body {"content": ...},
        # reply {"tokens": [...]} (server-context.cpp:6517-6554).
        log_request(self.path, body)
        prompt = body.get("content") or ""
        count = len(prompt.split()) + int(script.get("tokenize_bias") or 0)
        self._send_json(200, {"tokens": list(range(count))})

    def _handle_completion(self, script, body):
        global _request_count
        prompt = body.get("prompt") or ""
        with _lock:
            is_warmup = prompt == WARMUP_PROMPT
            if not is_warmup:
                _request_count += 1  # the warm-up probe never advances the counter
            count = _request_count
            repeat = (not is_warmup) and prompt in _seen_prompts
            if not is_warmup:
                _seen_prompts.add(prompt)
        log_request(self.path, body)
        if not is_warmup and self._inject_error(script, count):
            return
        timings = pick_timings(script, count)
        cache = script.get("prefix_cache") or {}
        if repeat and cache.get("enabled", True):
            # Prefix-cache hit: tokens served from cache, prompt time collapses
            # (plan-m3 deliverable 4).
            timings["cache_n"] = int(cache.get("cache_n") or timings.get("prompt_n") or 0)
            timings["prompt_ms"] = float(cache.get("repeat_prompt_ms", 1.0))
        if body.get("stream"):
            self._stream_completion(script, timings)
        else:
            delay = float(script.get("request_delay_s") or 0.0)
            if delay:
                time.sleep(delay)
            self._send_json(200, {"content": "tok", "stop": True, "timings": timings})

    def _inject_error(self, script, count):
        errors = script.get("errors") or {}
        every_n = int(errors.get("every_n") or 0)
        if not every_n or count % every_n:
            return False
        self._send_json(int(errors.get("status") or 500),
                        {"error": {"message": "fake llama-server: injected error"}})
        return True

    def _handle_chat(self, script, body):
        # Streamed chat reply as verified against llama.cpp 3bc92c891: delta
        # chunks (reasoning_content, content), then a chunk with finish_reason
        # and timings. Script keys: chat_answer {field: text}, and
        # chat_stream_error (an error event in place of the answer).
        global _request_count
        with _lock:
            _request_count += 1
            count = _request_count
        log_request(self.path, body)
        if self._inject_error(script, count):
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if script.get("chat_stream_error"):
            events = [{"error": {"message": script["chat_stream_error"]}}]
        else:
            answer = script.get("chat_answer")
            if answer is None:
                answer = {"reasoning_content": "thinking it over",
                          "content": "here is the change"}
            events = [{"choices": [{"delta": {field: part}}]}
                      for field, text in answer.items()
                      for part in (text[:5], text[5:])]
            events.append({"choices": [{"delta": {}, "finish_reason": "stop"}],
                           "timings": pick_timings(script, count)})
        for event in events:
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\\n\\n")
        self.wfile.write(b"data: [DONE]\\n\\n")

    def _stream_completion(self, script, timings):
        # SSE wire format "data: {json}\\n\\n" (server-common.cpp:2001/2021);
        # the final event carries the timings object.
        chunks = int(script.get("chunks") or 0)
        n_chunks = chunks if chunks > 0 else 1
        first_delay = float(script.get("first_chunk_delay_s") or 0.0)
        interval = float(script.get("chunk_interval_s") or 0.0)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for index in range(n_chunks):
            if index == 0 and first_delay:
                time.sleep(first_delay)
            elif index > 0 and interval:
                time.sleep(interval)
            event = {"content": "tok", "stop": index == n_chunks - 1}
            if index == n_chunks - 1:
                event["timings"] = timings
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\\n\\n")
            self.wfile.flush()

    def _send_json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass


def main(argv):
    if INVOCATION_LOG:
        with open(INVOCATION_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(argv) + "\\n")
    if not argv or argv[0] == "--help":
        sys.stdout.write(HELP_TEXT)
        return 0
    if argv[0] == "--version":
        sys.stderr.write(VERSION_TEXT)
        return VERSION_EXIT
    if argv[0] == "--list-devices":
        sys.stdout.write(DEVICES_TEXT)
        return 0
    if SCENARIO == "oom_before_health":
        sys.stderr.write("ggml_backend_cuda: failed to allocate 16384 MiB: out of memory\\n")
        return 1
    if SCENARIO == "early_exit":
        sys.stderr.write("fake llama-server: failed to load model\\n")
        return 3
    if SCENARIO == "never_ready":
        time.sleep(3600)  # never binds; dies on SIGTERM (start-timeout path)
        return 0
    host, port = "127.0.0.1", 0
    for i, token in enumerate(argv):
        if token == "--host" and i + 1 < len(argv):
            host = argv[i + 1]
        elif token == "--port" and i + 1 < len(argv):
            port = int(argv[i + 1])
    if PIDFILE:
        with open(PIDFILE, "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()))
    server = http.server.ThreadingHTTPServer((host, port), ServerHandler)
    stop = threading.Event()

    def on_term(signum, frame):
        if SCENARIO == "hang":
            return  # ignore SIGTERM: the runner must SIGKILL after the grace period
        stop.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, on_term)  # what Windows has for SIGTERM
    threading.Thread(target=server.serve_forever, daemon=True).start()
    while not stop.is_set():
        time.sleep(0.05)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
'''
)


def make_fake_bench(path: Path, *, scenario: str = "ok", invocation_log: Path | None = None,
                    version_supported: bool = True, help_text: str = BENCH_HELP_TEXT,
                    devices_text: str = FAKE_DEVICES_TEXT) -> Path:
    """Scripted fake llama-bench; scenario + invocation log baked in."""
    return write_program(
        path,
        _FAKE_BENCH_TEMPLATE.substitute(
            INVOCATION_LOG=_baked(invocation_log),
            SCENARIO=scenario,
            VERSION_TEXT=VERSION_OK_TEXT if version_supported else VERSION_UNSUPPORTED_TEXT,
            HELP_TEXT=help_text,
            DEVICES_TEXT=devices_text,
            VERSION_EXIT=0 if version_supported else 1,
        ),
    )


def make_fake_server(path: Path, *, scenario: str = "ready",
                     invocation_log: Path | None = None, pidfile: Path | None = None,
                     version_supported: bool = True, help_text: str = SERVER_HELP_TEXT,
                     devices_text: str = FAKE_DEVICES_TEXT,
                     script_file: Path | None = None,
                     request_log: Path | None = None) -> Path:
    """Scripted fake llama-server; scenario + invocation log + pidfile baked in.
    ``script_file`` is re-read on every request (tests write it before the
    trial runs); ``request_log`` captures /tokenize, /completion and chat request
    bodies (plan-m3 deliverable 4)."""
    return write_program(
        path,
        _FAKE_SERVER_TEMPLATE.substitute(
            INVOCATION_LOG=_baked(invocation_log),
            PIDFILE=_baked(pidfile),
            SCRIPT_FILE=_baked(script_file),
            REQUEST_LOG=_baked(request_log),
            WARMUP_PROMPT=WARMUP_PROMPT,
            SCENARIO=scenario,
            VERSION_TEXT=VERSION_OK_TEXT if version_supported else VERSION_UNSUPPORTED_TEXT,
            HELP_TEXT=help_text,
            DEVICES_TEXT=devices_text,
            VERSION_EXIT=0 if version_supported else 1,
        ),
    )


def make_fake_build(root: str | Path, *, bench_scenario: str = "ok",
                    server_scenario: str = "ready", invocation_log: Path | None = None,
                    pidfile: Path | None = None, version_supported: bool = True,
                    server_script_file: Path | None = None,
                    request_log: Path | None = None) -> Path:
    """Build dir (bin/ layout) with runnable fake binaries. llama-server and
    llama-bench handle --version/--help/--list-devices (capability scan and
    preflight) and run their baked scenario otherwise. llama-perplexity stays a
    plain stub (never run in M2). The M3 server extras (script file, request
    capture) apply to llama-server only."""
    root = Path(root)
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    make_fake_bench(bin_dir / "llama-bench", scenario=bench_scenario,
                    invocation_log=invocation_log, version_supported=version_supported)
    make_fake_server(bin_dir / "llama-server", scenario=server_scenario,
                     invocation_log=invocation_log, pidfile=pidfile,
                     version_supported=version_supported,
                     script_file=server_script_file, request_log=request_log)
    make_stub_tool(bin_dir / "llama-perplexity",
                   version_text=VERSION_OK_TEXT if version_supported else VERSION_UNSUPPORTED_TEXT,
                   version_exit=0 if version_supported else 1,
                   help_text=PPL_HELP_TEXT)
    (bin_dir / "libggml-hip.so").write_text("")
    return root


# ------------------------------------------------------- fake proc/sysfs roots

MEMINFO_FIXTURE = (
    "MemTotal:       31935772 kB\n"
    "MemFree:         1048576 kB\n"
    "MemAvailable:   19264200 kB\n"
    "SwapTotal:      31935484 kB\n"
    "SwapFree:              0 kB\n"
    "Dirty:               123 kB\n"
)


def make_fake_proc_root(root: str | Path, processes: dict[int, str] | None = None,
                        meminfo: str | None = None) -> Path:
    """Fake /proc: numeric pid dirs with cmdline files (NUL-joined), plus
    meminfo. ``processes`` maps pid -> space-joined cmdline."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for pid, cmdline in (processes or {}).items():
        pid_dir = root / str(pid)
        pid_dir.mkdir(parents=True, exist_ok=True)
        (pid_dir / "cmdline").write_bytes(cmdline.encode("utf-8").replace(b" ", b"\0"))
    if meminfo is not None:
        (root / "meminfo").write_text(meminfo)
    return root


def make_fake_sysfs(root: str | Path, *, dgpu_id: str = "0x73a5",
                    igpu_id: str = "0x164e", hwmon: bool = True) -> Path:
    """Fake /sys/class/drm. card0 is the iGPU and is listed FIRST so tests prove
    the dGPU is selected by PCI device id, never enumeration order. Values match
    the verified layout on the real box (temps m°C, clocks Hz, power µW)."""
    root = Path(root)
    for name, pci in (("card0", igpu_id), ("card1", dgpu_id)):
        dev = root / name / "device"
        dev.mkdir(parents=True, exist_ok=True)
        (dev / "device").write_text(pci + "\n")
        (dev / "mem_info_vram_used").write_text("17101434880\n")
        (dev / "mem_info_vram_total").write_text("17163091968\n")
        (dev / "gpu_busy_percent").write_text("37\n")
        if hwmon:
            hwm = dev / "hwmon" / "hwmon3"
            hwm.mkdir(parents=True, exist_ok=True)
            (hwm / "temp1_label").write_text("edge\n")
            (hwm / "temp1_input").write_text("61000\n")
            (hwm / "temp2_label").write_text("junction\n")
            (hwm / "temp2_input").write_text("71000\n")
            (hwm / "temp3_label").write_text("mem\n")
            (hwm / "temp3_input").write_text("58000\n")
            (hwm / "freq1_label").write_text("sclk\n")
            (hwm / "freq1_input").write_text("1000000000\n")
            (hwm / "freq2_label").write_text("mclk\n")
            (hwm / "freq2_input").write_text("96000000\n")
            (hwm / "power1_average").write_text("88000000\n")
            (hwm / "fan1_input").write_text("1050\n")
    return root
