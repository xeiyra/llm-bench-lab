"""Simple mode's start page and copy blocks (plan-simple-mode phase 6).

:func:`prepare` turns what the user picked (a scanned model, or a llama-swap
entry) into everything a ``simple`` experiment needs, plus what to tell them
before the start; :func:`paste_blocks` renders the command and llama-swap entry
to copy afterwards. No runner or web imports, no model load; the llama-swap
config is only ever read.
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .. import llamacpp
from ..benchmarks import agent_replay
from ..config import Config
from ..core import hostos
from ..core.capability import CANONICAL_FLAGS, first_gpu
from ..db.repo import list_builds, list_models
from ..optimizer import estimate_experiment_seconds
from ..optimizer.simple_search import ModelShape, Verdict, max_trials, next_step
from ..placement import (
    estimate_for_model,
    estimate_placement,
    read_model_header,
    resolve_budgets,
)
from .experiments import create_simple_experiment, numeric, simple_budgets
from .llamaswap import (
    expand_cmd,
    load_config,
    model_path,
    quote,
    render_tokens,
    split_command,
    unknown_args,
)
from .start_point import build_start_point

# The context size suggested for a new model, and the smallest one the test
# conversation fits in.
N_CTX_DEFAULT = 40960
N_CTX_MIN = agent_replay.MIN_FIRST_PROMPT_TOKENS + agent_replay.CONTEXT_RESERVE_TOKENS
CACHE_QUALITIES = ("q8_0", "f16", "q4_0")
# The graphics memory sliders: their step, and the lowest limit they offer.
VRAM_LIMIT_STEP_MB = 512
VRAM_LIMIT_MIN_MB = 1024
# Where the copied command listens; llama-swap picks its own port.
COMMAND_PORT = "8080"

_LEFTOVER_MACRO_RE = re.compile(r"\$\{(?!(?:PORT|MODEL_ID|PID)\})[^}]*\}")
_FILE_SETTINGS = {"spec_draft_model": "helper (draft) model file",
                  "chat_template_file": "chat template file"}


@dataclass
class Setup:
    """One choice on the start page, checked. ``blockers`` stop the start;
    ``notes`` are things to know before it."""

    question: str
    quick: bool
    cache_quality: str
    blockers: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    model: dict[str, Any] | None = None
    entry: str | None = None
    build: dict[str, Any] | None = None
    device: str | None = None
    n_ctx: int | None = None
    start: dict[str, Any] | None = None
    seconds: float | None = None
    cmd_sha: str | None = None
    vram_limit_mb: int | None = None  # None: no limit beyond vram_max_mb
    vram_min_mb: int | None = None  # None: no minimum
    vram_max_mb: int | None = None  # the most a limit can be; None when unknown
    vram_total_mb: int | None = None


def llamaswap_models(config: Config) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """``(llama-swap config, its models)``; None when the config key is unset,
    the file cannot be read or it lists no models."""
    if config.llamaswap_config is None:
        return None
    try:
        swap = load_config(config.llamaswap_config)
    except (OSError, ValueError, yaml.YAMLError):
        return None
    models = swap.get("models")
    return (swap, models) if isinstance(models, dict) and models else None


def model_name(model: dict[str, Any]) -> str:
    path = str(llamacpp.main_model_path(model) or "")
    return Path(path).stem or path


def usable_models(conn) -> list[dict[str, Any]]:
    """The scanned models whose file is still there (a rescan keeps the rows of
    moved files)."""
    return [m for m in list_models(conn)
            if Path(str(llamacpp.main_model_path(m))).is_file()]


def _program_path(program: str, config: Config) -> str:
    """The entry's program as a full path. A relative one counts from the folder
    of the llama-swap config, where llama-swap is normally started."""
    if hostos.IS_WINDOWS and not program.lower().endswith(".exe"):
        program += ".exe"  # Windows starts it without, but the file has it
    if "/" not in program and os.sep not in program:
        return program  # found through PATH
    return os.path.normpath(config.llamaswap_config.parent / os.path.expanduser(program))


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _newness(build: dict[str, Any]) -> tuple[int, int]:
    """llama.cpp's build number (0 when unknown), then the order of detection."""
    number = re.search(r"\(build (\d+),", build.get("version_string") or "")
    return (int(number.group(1)) if number else 0, build["id"])


def _pick_build(builds: list[dict[str, Any]], config: Config,
                program: str | None = None) -> dict[str, Any] | None:
    """The build the entry's program belongs to, else the default, else the
    newest one that sees a graphics card."""
    usable = [b for b in builds if b.get("server_path")]
    if program:
        real = os.path.realpath(program)
        for build in usable:
            if os.path.realpath(build["server_path"]) == real:
                return build
    for build in usable:
        if build.get("label") == config.default_build:
            return build
    with_gpu = [b for b in usable if first_gpu(b.get("devices") or [])]
    return max(with_gpu or usable, key=_newness, default=None)


def _pick_device(build: dict[str, Any], config: Config) -> str | None:
    devices = [d for d in build.get("devices") or [] if isinstance(d, dict)]
    names = [d.get("device") for d in devices]
    for wanted in config.default_devices:
        if wanted in names:
            return wanted
    return first_gpu(devices)


def measured_card(builds: list[dict[str, Any]], config: Config) -> dict[str, Any] | None:
    """The device entry a new measurement would use; None when there is none."""
    build = _pick_build(builds, config)
    if build is None:
        return None
    device = _pick_device(build, config)
    return next((d for d in build.get("devices") or [] if d.get("device") == device), None)


def prepare(conn, config: Config, *, question: str = "new", model_id: int | None = None,
            entry: str | None = None, n_ctx: int | None = None, quick: bool = False,
            cache_quality: str = "q8_0", vram_limit_mb: int | None = None,
            vram_min_mb: int | None = None) -> Setup:
    """Check one choice. Never raises for a bad choice: the reasons are in
    ``blockers``. Missing ``model_id``/``entry``/``n_ctx`` get the default."""
    setup = Setup(question="current" if question == "current" else "new", quick=quick,
                  cache_quality=cache_quality if cache_quality in CACHE_QUALITIES else "q8_0",
                  vram_limit_mb=vram_limit_mb,
                  vram_min_mb=None if question == "current" else vram_min_mb)
    models = usable_models(conn)
    builds = list_builds(conn)
    if setup.question == "current":
        _prepare_current(setup, config, models, builds, entry, n_ctx)
    else:
        _prepare_new(setup, config, models, builds, model_id, n_ctx)
    if setup.n_ctx:
        setup.seconds = estimate_experiment_seconds(
            max_trials(setup.question == "new", quick), ["agent_replay"], 1, setup.n_ctx)
    return setup


def _check_limit(setup: Setup, config: Config) -> None:
    """Fill in how far the limits can go on the chosen card. A limit at the top
    of its slider, or a minimum at the bottom, is none."""
    info = next((d for d in setup.build.get("devices") or []
                 if d.get("device") == setup.device), None)
    budgets = resolve_budgets(config, info, config.proc_root)
    if budgets is None:
        return
    setup.vram_total_mb = int(info["vram_mb"])
    setup.vram_max_mb = budgets["vram_budget_mb"]
    if setup.vram_limit_mb is not None and setup.vram_limit_mb >= setup.vram_max_mb:
        setup.vram_limit_mb = None
    if setup.vram_min_mb is not None:
        setup.vram_min_mb = min(setup.vram_min_mb, setup.vram_limit_mb or setup.vram_max_mb)
        if setup.vram_min_mb <= setup.vram_max_mb % VRAM_LIMIT_STEP_MB:
            setup.vram_min_mb = None


def _prepare_new(setup: Setup, config: Config, models: list[dict[str, Any]],
                 builds: list[dict[str, Any]], model_id: int | None,
                 n_ctx: int | None) -> None:
    model = (next((m for m in models if m["id"] == model_id), None) if model_id is not None
             else next(iter(models), None))
    setup.model = model
    setup.build = build = _pick_build(builds, config)
    if model is None:
        setup.blockers.append("No model has been added yet." if not models
                              else "That model is no longer in the list.")
        return
    trained = model.get("n_ctx_train")
    setup.n_ctx = n_ctx or min(N_CTX_DEFAULT, trained or N_CTX_DEFAULT)
    if build is None:
        setup.blockers.append("No llama.cpp build was found. Scan for builds first.")
        return
    setup.device = _pick_device(build, config)
    if setup.device is None:
        setup.blockers.append("This llama.cpp build sees no graphics card.")
        return
    _check_limit(setup, config)
    if setup.n_ctx < N_CTX_MIN:
        setup.blockers.append(f"The context size must be at least {N_CTX_MIN} tokens: the test "
                              "conversation does not fit in less.")
        return
    if trained and setup.n_ctx > trained:
        setup.notes.append(f"This model was made for a context of up to {trained} tokens. "
                           "Larger may give worse answers.")
    tensors, facts = read_model_header(model)
    if tensors is None or facts is None:
        setup.blockers.append("The model file is damaged or not a GGUF file the lab can read.")
        return
    budgets = simple_budgets(config, build, setup.device, setup.vram_limit_mb,
                             setup.vram_min_mb)
    start = build_start_point(
        model, vram_budget_mb=budgets["vram_budget_mb"] if budgets else float("inf"),
        ram_budget_mb=budgets["ram_budget_mb"] if budgets else float("inf"),
        cache_quality=setup.cache_quality, n_ctx=setup.n_ctx)["settings"]
    missing = llamacpp.unsupported_config_keys(start, build.get("capabilities") or {})
    setup.start = {k: v for k, v in start.items() if k not in missing}
    if budgets is None:
        return

    shape = ModelShape(n_layers=int(facts.get("n_layer") or 0),
                       is_moe=bool(facts.get("is_moe")),
                       has_mtp=(facts.get("mtp_layers") or 0) > 0)

    def nothing_fits(floor: float) -> bool:
        def fits(settings: dict[str, Any]) -> bool:
            estimate = estimate_placement(facts, tensors, settings,
                                          sidecars=model.get("sidecar_files") or [])
            return (floor <= estimate["vram_peak_mb"] <= budgets["vram_budget_mb"]
                    and estimate["ram_peak_mb"] <= budgets["ram_budget_mb"])
        # The search itself says whether it would run anything at all.
        return isinstance(next_step(setup.start, shape, new_model=True, quick=setup.quick,
                                    fits=fits, trials=[]), Verdict)

    if nothing_fits(budgets["vram_floor_mb"]):
        if budgets["vram_floor_mb"] and not nothing_fits(0):
            setup.blockers.append(
                "By our estimate no settings we would start with use at least "
                f"{setup.vram_min_mb / 1024:.1f} GB of graphics memory. Lower the least the "
                "model should use, under “Graphics memory”.")
        elif setup.vram_limit_mb is not None:
            setup.blockers.append(
                "By our estimate this model does not fit in "
                f"{setup.vram_limit_mb / 1024:.1f} GB of graphics memory and the normal "
                f"memory of this computer at a context of {setup.n_ctx} tokens. Raise the "
                "limit under “Graphics memory”, or try a smaller context size, q4_0 under Options, or "
                "a smaller model file.")
        else:
            setup.blockers.append(
                "By our estimate this model does not fit in the memory of this computer at "
                f"a context of {setup.n_ctx} tokens. Try a smaller context size, q4_0 under "
                "Options, or a smaller model file.")


def _prepare_current(setup: Setup, config: Config, models: list[dict[str, Any]],
                     builds: list[dict[str, Any]], entry: str | None,
                     n_ctx: int | None) -> None:
    swap = llamaswap_models(config)
    if swap is None:
        setup.blockers.append("No llama-swap config can be read, so there is nothing to "
                              "improve on.")
        return
    swap_config, entries = swap
    setup.entry = name = entry or str(next(iter(entries)))
    if name not in entries:
        setup.blockers.append(f"There is no entry “{name}” in your llama-swap config.")
        return
    block = entries[name]
    try:
        cmd = expand_cmd(block, swap_config)
        parsed = split_command(cmd)
    except ValueError as exc:
        setup.blockers.append(f"The command of this entry cannot be read: {exc}.")
        return
    setup.cmd_sha = _digest(cmd)
    program = parsed["tokens"][0] if parsed["tokens"] else ""
    if not Path(program).name.startswith("llama-server"):
        setup.blockers.append("This entry does not start llama-server directly (it starts "
                              f"“{program}”), so it cannot be measured.")
        return
    program = _program_path(program, config)
    settings = dict(parsed["settings"])
    extra = unknown_args(parsed)
    path = model_path(parsed)
    if any(_LEFTOVER_MACRO_RE.search(str(v)) for v in [path, *settings.values(), *extra]):
        setup.blockers.append("This entry uses a ${…} value that llama-swap fills in when it "
                              "runs (for example from the environment). The lab cannot know "
                              "it, so write the value into the entry first.")
        return
    if not path:
        setup.blockers.append("This entry names no model file (-m). The lab can only measure "
                              "a model file on this computer.")
        return
    real = os.path.realpath(path)
    model = next((m for m in models
                  if real in (os.path.realpath(p) for p in m.get("shard_paths") or [])), None)
    if model is None:
        setup.blockers.append(f"The model file {path} is not among your scanned models. Add its "
                              "folder on the Models page (under “advanced view”), then come "
                              "back.")
        return
    setup.model = model
    main = str(llamacpp.main_model_path(model))
    if os.path.realpath(main) != real:
        setup.blockers.append(f"The folder of {Path(path).name} holds several model files, and "
                              f"the lab measures only the first one ({Path(main).name}). Put "
                              "this file in a folder of its own, add that folder on the "
                              "Models page and point the entry at it.")
        return
    for key, label in _FILE_SETTINGS.items():
        file = settings.get(key)
        if file and not Path(str(file)).is_file():
            setup.blockers.append(f"The {label} of this entry was not found: {file}. Use the "
                                  "full path in the entry.")
    setup.build = build = _pick_build(builds, config, program)
    if build is None:
        setup.blockers.append("No llama.cpp build was found. Scan for builds first.")
        return
    wanted = settings.pop("device", None)
    if wanted == "none":
        setup.blockers.append("This entry runs without the graphics card (--device none). The "
                              "lab only measures models on a graphics card.")
        return
    device = wanted or _pick_device(build, config)
    info = next((d for d in build.get("devices") or [] if d.get("device") == device), None)
    if info is None:
        setup.blockers.append(
            f"This entry uses the graphics card “{device}”, which the lab cannot measure (it "
            "measures one card that the build lists).")
        return
    setup.device = device
    _check_limit(setup, config)
    unsupported = llamacpp.unsupported_config_keys(settings, build.get("capabilities") or {})
    if unsupported:
        flags = ", ".join(CANONICAL_FLAGS[key]["llama-server"][-1] for key in unsupported)
        setup.blockers.append(f"The lab's llama.cpp build ({build['label']}) does not know "
                              f"these options of the entry: {flags}. Scan the build the entry "
                              "uses on the Builds page.")
    try:
        llamacpp.check_extra_args("llama-server", extra)
    except llamacpp.ExtraArgsCollision:
        setup.blockers.append("An option in this entry is missing its value, so the command "
                              "cannot be read safely. Check the entry.")

    written = str(settings.get("n_ctx") or "0")
    entry_ctx = int(written) if written.isdecimal() else 0
    setup.n_ctx = n_ctx or entry_ctx or model.get("n_ctx_train") or N_CTX_DEFAULT
    parallel = str(settings.get("parallel") or "1")
    slots = max(1, int(parallel)) if parallel.isdecimal() else 1
    if setup.n_ctx // slots < N_CTX_MIN:
        share = (f" This entry splits it between {slots} conversations at once, so each gets "
                 f"{setup.n_ctx // slots}." if slots > 1 else "")
        setup.blockers.append(f"The test conversation needs a context of at least {N_CTX_MIN} "
                              f"tokens.{share}")
    setup.start = {**settings, "n_ctx": setup.n_ctx}
    if extra:
        setup.start["extra_args"] = extra
    if setup.vram_limit_mb is not None and not setup.blockers:
        today = estimate_for_model(model, numeric(setup.start))
        if today and today["vram_peak_mb"] > setup.vram_limit_mb:
            setup.blockers.append(
                f"By our estimate this entry uses {today['vram_peak_mb'] / 1024:.1f} GB of "
                f"graphics memory, more than your limit of {setup.vram_limit_mb / 1024:.1f} GB. "
                "Raise the limit under “Graphics memory”, or use “Find settings for a model” to find settings that "
                "stay under it.")

    if isinstance(block, dict) and block.get("env"):
        setup.notes.append("This entry sets environment variables (“env:”). They are not used "
                           "while measuring, so speeds can differ from what you see normally.")
    if os.path.realpath(program) != os.path.realpath(build["server_path"]):
        setup.notes.append(f"The entry starts another llama-server than the one measured here "
                           f"(build {build['label']}). Speeds can differ.")
    if not wanted:
        setup.notes.append(f"The entry names no graphics card. It is measured on {device}.")
    if entry_ctx and setup.n_ctx != entry_ctx:
        setup.notes.append(f"The entry has a context size of {entry_ctx}; you chose "
                           f"{setup.n_ctx}.")


def create(conn, config: Config, setup: Setup) -> int:
    """The ``simple`` experiment for a checked choice; ValueError with the
    first blocker when it cannot be measured."""
    if setup.blockers:
        raise ValueError(setup.blockers[0])
    new_model = setup.question == "new"
    info = next(d for d in setup.build["devices"] if d.get("device") == setup.device)
    return create_simple_experiment(
        conn, config, build_id=setup.build["id"], model_id=setup.model["id"],
        name=(f"Find settings: {model_name(setup.model)}" if new_model
              else f"Improve: {setup.entry}"),
        device=setup.device, start=setup.start, new_model=new_model, quick=setup.quick,
        vram_limit_mb=setup.vram_limit_mb, vram_min_mb=setup.vram_min_mb,
        allow_igpu=bool(info.get("is_igpu")),
        info={"entry": setup.entry, "cmd_sha": setup.cmd_sha, "n_ctx": setup.n_ctx})


# ------------------------------------------------------------------ copy blocks

class _Literal(str):
    """A string YAML writes as a ``|`` block."""


class _Dumper(yaml.SafeDumper):
    pass


_Dumper.add_representer(_Literal, lambda dumper, value: dumper.represent_scalar(
    "tag:yaml.org,2002:str", value, style="|"))


def _command_lines(tokens: list[str]) -> list[str]:
    """One line per option (with its value), the program first."""
    lines: list[list[str]] = []
    for token in tokens:
        option = token.startswith("-") and not token[1:2].isdigit()
        if option or not lines:
            lines.append([token])
        else:
            lines[-1].append(token)
    return [" ".join(line) for line in lines]


def _shell(tokens: list[str]) -> str:
    lines = _command_lines([hostos.quote_arg(token) for token in tokens])
    if hostos.IS_WINDOWS:
        call = "& " if lines[0].startswith("'") else ""
        return call + " `\n  ".join(lines)
    return " \\\n  ".join(lines)


def _entry_text(name: str, block: dict[str, Any], tokens: list[str]) -> str:
    """The block to put under ``models:``."""
    cmd = _Literal("\n".join(_command_lines([quote(token) for token in tokens])) + "\n")
    text = yaml.dump({name: {**block, "cmd": cmd}}, Dumper=_Dumper, sort_keys=False,
                     allow_unicode=True, width=10_000)
    return "".join(f"  {line}" for line in text.splitlines(keepends=True))


def _same(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is b
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


def paste_blocks(config: Config, experiment: dict[str, Any], build: dict[str, Any] | None,
                 model: dict[str, Any] | None, chosen: dict[str, Any],
                 start: dict[str, Any]) -> dict[str, Any]:
    """``{command, entry, path, note}`` for the ``chosen`` settings of a search
    that began at ``start``. ``entry`` is None without a llama-swap config."""
    info = (experiment.get("strategy") or {}).get("info") or {}
    name = info.get("entry")
    swap = llamaswap_models(config)
    path = str(config.llamaswap_config) if swap else None
    note = parsed = None
    if name and swap and name in swap[1]:
        swap_config, entries = swap
        try:
            cmd = expand_cmd(entries[name], swap_config)
            parsed = split_command(cmd)
        except ValueError:
            pass  # edited into something unreadable: as if it were gone
    if parsed is not None:
        changes = {key: value for key, value in chosen.items()
                   if key != "extra_args" and not _same(start.get(key), value)}
        if not _same(parsed["settings"].get("n_ctx"), chosen.get("n_ctx")):
            changes["n_ctx"] = chosen.get("n_ctx")
        # Turning guessing ahead off means leaving its options out.
        remove = [key for key in start if key.startswith("spec") and key not in chosen]
        tokens = render_tokens(parsed, changes, remove)
        command = _shell([t.replace("${PORT}", COMMAND_PORT).replace("${MODEL_ID}", name)
                          for t in [_program_path(tokens[0], config), *tokens[1:]]])
        if _digest(cmd) != info.get("cmd_sha"):
            note = ("This entry was changed after it was measured. Only the settings that "
                    "differ in the result are changed in what you see here.")
        elif entries[name].get("env"):
            note = ("The entry's environment variables (“env:”) are kept in the entry but "
                    "are not part of the command.")
        return {"command": command, "entry": _entry_text(name, entries[name], tokens),
                "path": path, "note": note}
    if not build or not model:
        return {"command": None, "entry": None, "path": None,
                "note": "The model or the llama.cpp build of this result is gone."}
    if name:
        note = f"The entry “{name}” can no longer be read from your llama-swap config."
    device = (experiment.get("devices") or [None])[0]
    argv, _ = llamacpp.build_command(
        "llama-server", {"device": device, **chosen}, binary=build["server_path"],
        model_path=llamacpp.main_model_path(model))
    command = _shell([*argv, "--port", COMMAND_PORT])
    env = hostos.library_env(build["lib_dir"])
    for key, value in env.items():
        command = f"{key}={shlex.quote(value)} \\\n  {command}"
    entry = None
    if swap:
        block = {"cmd": "", **({"env": [f"{k}={v}" for k, v in env.items()]} if env else {})}
        entry = _entry_text(name or model_name(model), block, [*argv, "--port", "${PORT}"])
    return {"command": command, "entry": entry, "path": path, "note": note}
