"""Invented data for simple mode's pages: a synthesized model, a made-up
llama-swap config and searches run with the stub runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from fakes import write_gguf
from lbl.core import hostos
from lbl.db import connect
from lbl.db.repo import upsert_model
from lbl.services import simple
from lbl.services.models import scan_model_dir
from m2_support import seed_env
from test_simple_queue import LAYERS, SearchRunner, finish, write_model

ENTRY = "daily"
# What someone might run today: macros, options the lab does not know, a key.
CURRENT_CMD = (
    "{server} -m {model} --port ${PORT} -c 16384 -ngl 99 -fa on -b 1024 -ub 1024\n"
    "# a comment llama-swap strips\n"
    "--n-cpu-moe 2 --spec-type draft-mtp --spec-draft-n-max 4 --draft-p-min=0.2\n"
    "${sampling} --no-mmap -ot \"blk\\..*=CPU\" --alias my-model --api-key not-a-real-key"
)
SAMPLING = "--temp 0.7 --top-p 0.9"


def write_dense_model(folder: Path, *, draft_dir: Path) -> Path:
    """A model without MTP layers and, in its own folder, a helper draft file."""
    folder.mkdir(parents=True, exist_ok=True)
    draft_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "general.architecture": "testarch",
        "testarch.block_count": LAYERS,
        "testarch.context_length": 65536,
        "testarch.attention.head_count_kv": 2,
        "testarch.attention.key_length": 128,
        "testarch.attention.value_length": 128,
    }
    tensors = [("token_embd.weight", [256, 100], 0, b"\0" * 102400)]
    tensors += [(f"blk.{i}.ffn_up.weight", [512, 256], 14, b"\2" * 512) for i in range(LAYERS)]
    write_gguf(folder / "dense.gguf", meta, tensors)
    write_gguf(draft_dir / "helper.gguf", {**meta, "general.architecture": "dflash"},
               tensors[:2])
    return draft_dir / "helper.gguf"


def make_env(tmp_path: Path, *, cmd: str | None = CURRENT_CMD, moe: bool = True,
             entry_extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Database, fake build, one scanned model and (unless ``cmd`` is None) a
    llama-swap config with one entry."""
    swap = tmp_path / "llama-swap.yaml"
    env = seed_env(tmp_path, with_trial=False, config_overrides=(
        {"llamaswap_config": swap} if cmd is not None else None))
    (tmp_path / "proc" / "meminfo").write_text("MemTotal:       32000000 kB\n")
    folder = tmp_path / "models" / ("moe" if moe else "dense")
    draft = None
    if moe:
        folder.parent.mkdir()
        write_model(folder)
    else:
        draft = write_dense_model(folder, draft_dir=tmp_path / "helpers")
    env["model_file"] = folder / ("model.gguf" if moe else "dense.gguf")
    env["server"] = env["build_root"] / "bin" / hostos.program_file("llama-server")
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        env["model_id"] = upsert_model(conn, scan_model_dir(folder))
    finally:
        conn.close()
    if cmd is not None:
        text = (cmd.replace("{server}", str(env["server"]))
                .replace("{model}", str(env["model_file"]))
                .replace("{draft}", str(draft)))
        swap.write_text(yaml.safe_dump({
            "macros": {"sampling": SAMPLING},
            "models": {ENTRY: {"cmd": text, "ttl": 600, **(entry_extra or {})}},
        }, sort_keys=False), encoding="utf-8")
        env["swap_file"] = swap
    return env


def database(env: dict[str, Any]):
    return connect(Path(env["config"].data_dir) / "lbl.db")


def prepare(env: dict[str, Any], **choice: Any) -> simple.Setup:
    if choice.get("question") != "current":
        choice.setdefault("model_id", env["model_id"])
    conn = database(env)
    try:
        return simple.prepare(conn, env["config"], **choice)
    finally:
        conn.close()


def create(env: dict[str, Any], **choice: Any) -> int:
    setup = prepare(env, **choice)
    conn = database(env)
    try:
        env["experiment_id"] = simple.create(conn, env["config"], setup)
    finally:
        conn.close()
    return env["experiment_id"]


def searched(env: dict[str, Any], machine=None, **choice: Any) -> dict[str, Any]:
    """Create from a choice and run the whole search on an invented machine."""
    create(env, **choice)
    stub = SearchRunner(machine) if machine else SearchRunner()
    return finish(env, stub)
