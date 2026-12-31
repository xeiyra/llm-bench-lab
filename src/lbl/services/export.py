"""Best-config export (SPEC §7.5, plan-m4 deliverable 7).

Three formats from any trial: (1) shell command for ``llama-server`` generated
by the adapter's command builder — the same code path as the runner —
shell-quoted, with ``LD_LIBRARY_PATH`` and the model/mmproj/shard/chat-template
paths carried by the config; (2) canonical JSON that round-trips the trial
config identically; (3) ``KEY=value`` env block (LD_LIBRARY_PATH + the
allowlisted runtime vars from the env snapshot). Comments carry build commit,
measured values and the trial id. No ini/preset. On Windows the command is
written for PowerShell and there is no ``LD_LIBRARY_PATH``.
"""

from __future__ import annotations

import json
import shlex
from typing import Any

from .. import llamacpp
from ..core import hostos
from ..db.repo import get_build, get_experiment, get_model, get_trial, list_measurements

EXPORT_FORMATS = ("shell", "json", "env")

# The exported command owns its port choice at run time; 8080 is the documented
# default for hand-running the export (the runner itself uses a random free port).
EXPORT_PORT = 8080


def _comment_lines(trial: dict[str, Any], build: dict[str, Any],
                   measurements: list[dict[str, Any]]) -> list[str]:
    lines = [
        "# llm-bench-lab trial export",
        f"# trial: {trial['id']} (experiment {trial['experiment_id']})",
        f"# build: {build.get('label')} commit {build.get('git_commit')}",
    ]
    for measurement in measurements:
        suffix = ""
        if measurement.get("context_depth") is not None:
            suffix += f" depth={measurement['context_depth']}"
        if measurement.get("unit"):
            suffix += f" unit={measurement['unit']}"
        lines.append(
            f"# measured: {measurement['metric']} mean={measurement['mean']}"
            f" n={measurement['n']}{suffix}"
        )
    return lines


def export_trial(trial: dict[str, Any], build: dict[str, Any],
                 model: dict[str, Any] | None, measurements: list[dict[str, Any]],
                 *, fmt: str = "shell", port: int = EXPORT_PORT) -> dict[str, Any]:
    """One export payload ``{"format", "content"}`` (text for shell/env, the
    JSON document for json). Raises ValueError for unknown formats."""
    config = trial["config"] or {}
    if fmt == "json":
        payload = {
            "trial_id": trial["id"],
            "build_commit": build.get("git_commit"),
            "config": config,
        }
        return {"format": "json",
                "content": json.dumps(payload, indent=2, sort_keys=True)}
    if fmt == "env":
        env = dict(trial.get("env_snapshot") or {})
        if "LD_LIBRARY_PATH" not in env and build.get("lib_dir"):
            env.update(hostos.library_env(build["lib_dir"]))
        lines = _comment_lines(trial, build, measurements)
        if "LD_LIBRARY_PATH" in env:
            lines.append(f"LD_LIBRARY_PATH={env['LD_LIBRARY_PATH']}")
        for key, value in sorted(env.items()):
            if key != "LD_LIBRARY_PATH":
                lines.append(f"{key}={value}")
        return {"format": "env", "content": "\n".join(lines) + "\n"}
    if fmt != "shell":
        raise ValueError(f"unknown export format {fmt!r} (expected shell|json|env)")
    model_path = llamacpp.main_model_path(model)
    argv, _dropped = llamacpp.build_server_command(config, build,
                                                  model_path=model_path, port=port)
    lines = _comment_lines(trial, build, measurements)
    if build.get("lib_dir"):
        lines += [f"export {key}={shlex.quote(value)}"
                  for key, value in hostos.library_env(build["lib_dir"]).items()]
    lines.append(llamacpp.shell_command(argv))
    return {"format": "shell", "content": "\n".join(lines) + "\n"}


def export_for_trial(conn, trial_id: int, fmt: str) -> dict[str, Any]:
    """Resolve + render one trial's export payload (SPEC §7.5). Shared by the
    M4 route (``GET /api/trials/{id}/export``) and the M5 alias
    (``GET /api/export/{id}``). Raises KeyError for an unknown trial and
    ValueError for an unknown format or a missing build."""
    if fmt not in EXPORT_FORMATS:
        raise ValueError(f"unknown format {fmt!r} (expected shell|json|env)")
    trial = get_trial(conn, trial_id)
    if trial is None:
        raise KeyError(f"unknown trial id {trial_id}")
    experiment = (get_experiment(conn, int(trial["experiment_id"]))
                  if trial.get("experiment_id") else None)
    build = (get_build(conn, experiment["build_id"])
             if experiment and experiment.get("build_id") else None)
    if build is None:
        raise ValueError("trial's experiment has no build; export needs one")
    model = get_model(conn, trial["model_id"]) if trial.get("model_id") else None
    measurements = list_measurements(conn, trial_id)
    return export_trial(trial, build, model, measurements, fmt=fmt)


def extension_for(fmt: str) -> str:
    """Content-Disposition extension per export format."""
    return {"shell": "ps1" if hostos.IS_WINDOWS else "sh", "json": "json", "env": "env"}[fmt]