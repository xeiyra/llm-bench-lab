"""Configuration: config.toml + environment variables (SPEC §10).

Secrets come from the environment only (``LBL_API_TOKEN``); a ``api_token``
key in config.toml is ignored. Env vars override config.toml, which overrides
the defaults below (SPEC §5.7 ships the defaults).
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

ENV_PREFIX = "LBL_"


class Config(BaseModel):
    bind_host: str = "127.0.0.1"
    bind_port: int = 8310

    data_dir: Path = Path("data")
    engines_dir: Path = Path.home() / "llama.cpp"
    model_roots: list[Path] = Field(default_factory=lambda: [Path.home() / "models"])

    # Defaults only; every experiment overrides these explicitly (SPEC §5.7, §9.4).
    # Empty means automatic: the newest build that sees a graphics card, and the
    # first such card in that build's device list.
    default_build: str = ""
    default_devices: list[str] = Field(default_factory=list)

    # Budgets (SPEC §5.7): vram_budget_mb = device_vram - vram_reserve_mb,
    # ram_budget_mb = MemTotal - ram_reserve_mb; ram_free_floor_mb aborts a trial.
    vram_reserve_mb: int = 512
    ram_reserve_mb: int = 6144
    ram_free_floor_mb: int = 1024
    # ram_pressure_abort also fires when system swap use grows by this much
    # over the trial's baseline (SPEC §5.4 step 6).
    ram_swap_delta_mb: int = 512
    # Placement-budget safety margin (SPEC §5.2 placement budget rule, §5.3):
    # estimated peaks must fit budget minus this margin; 0 by default.
    placement_margin_mb: int = 0

    # Timeouts and log caps (SPEC §5.4 step 4, §5.7). server_start_timeout_s is
    # the /health load timeout; server_stop_grace_s is the SIGTERM->SIGKILL grace.
    # Grace is a float so tests can inject sub-second values (plan-m2).
    server_start_timeout_s: int = 300
    server_stop_grace_s: float = 10.0
    telemetry_interval_hz: float = 2.0
    trial_log_cap_mb: float = 20
    output_capture_cap_mb: int = 2

    # Read-only source roots. Defaults are the live machine; tests and the
    # offline acceptance runs inject fake trees (plan-m2: sysfs base paths are
    # config-injectable). proc_root also backs the meminfo read and the
    # precondition process scan (detection only — nothing is ever killed).
    proc_root: str = "/proc"
    sysfs_root: str = "/sys/class/drm"
    # AMD telemetry selects the DRM card by PCI device id, never enumeration
    # order (SPEC §5.4). Empty means the AMD card with the most memory.
    gpu_device_id: str = ""

    # llama-swap config to read for the simple mode (plan-simple-mode D3):
    # optional, no default; the lab reads it read-only and never changes it.
    llamaswap_config: Path | None = None

    # Recovery hook (SPEC §5.4): empty by default, never run automatically,
    # only on an explicit UI/API click; the outcome is recorded in settings.
    recovery_hook_command: str = ""

    # Optuna Bayesian (SPEC §7.2, plan-m5): TPE/NSGA-II ask-and-tell tuning.
    # n_startup_trials is the random-warmup count before the surrogate guides;
    # max_failures_fraction of the budget pauses an experiment (with an alert);
    # optuna_seed pins the sampler seed when the experiment does not set one.
    optuna_n_startup_trials: int = 10
    max_failures_fraction: float = 0.2
    optuna_seed: int | None = None

    # Env-only secret; never read from config.toml, never logged or stored.
    api_token: str | None = Field(default=None, repr=False)

    @field_validator("llamaswap_config", mode="before")
    @classmethod
    def _empty_is_unset(cls, value: Any) -> Any:
        return None if value == "" else value

    @field_validator("engines_dir", "llamaswap_config")
    @classmethod
    def _expand_home(cls, value: Path | None) -> Path | None:
        return value.expanduser() if value is not None else None

    @field_validator("model_roots")
    @classmethod
    def _expand_home_each(cls, value: list[Path]) -> list[Path]:
        return [path.expanduser() for path in value]

    def public_summary(self) -> dict[str, Any]:
        """Config subset safe to expose via API/UI (no secrets)."""
        return {
            "bind_host": self.bind_host,
            "bind_port": self.bind_port,
            "data_dir": str(self.data_dir),
            "engines_dir": str(self.engines_dir),
            "model_roots": [str(p) for p in self.model_roots],
            "default_build": self.default_build,
            "default_devices": list(self.default_devices),
            "vram_reserve_mb": self.vram_reserve_mb,
            "ram_reserve_mb": self.ram_reserve_mb,
            "ram_free_floor_mb": self.ram_free_floor_mb,
            "ram_swap_delta_mb": self.ram_swap_delta_mb,
            "placement_margin_mb": self.placement_margin_mb,
            "server_start_timeout_s": self.server_start_timeout_s,
            "server_stop_grace_s": self.server_stop_grace_s,
            "telemetry_interval_hz": self.telemetry_interval_hz,
            "trial_log_cap_mb": self.trial_log_cap_mb,
            "output_capture_cap_mb": self.output_capture_cap_mb,
            "proc_root": self.proc_root,
            "sysfs_root": self.sysfs_root,
            "gpu_device_id": self.gpu_device_id,
            "llamaswap_config": (
                str(self.llamaswap_config) if self.llamaswap_config is not None else None
            ),
            "recovery_hook_command": self.recovery_hook_command,
            "optuna_n_startup_trials": self.optuna_n_startup_trials,
            "max_failures_fraction": self.max_failures_fraction,
            "optuna_seed": self.optuna_seed,
        }


def _env_overrides() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in Config.model_fields:
        if name == "api_token":
            continue  # env-only secret, handled separately in load_config
        raw = os.environ.get(ENV_PREFIX + name.upper())
        if raw is None:
            continue
        if name in ("default_devices", "model_roots"):
            out[name] = [part.strip() for part in raw.split(",") if part.strip()]
        else:
            out[name] = raw  # pydantic coerces str -> int/float/Path
    return out


def load_config(path: str | Path | None = None) -> Config:
    """Load config.toml (if present) + env. ``path=None`` -> ./config.toml."""
    config_path = Path(path) if path is not None else Path("config.toml")
    file_values: dict[str, Any] = {}
    if config_path.is_file():
        with config_path.open("rb") as fh:
            file_values = tomllib.load(fh)
    file_values.pop("api_token", None)  # secrets env-only
    return Config(
        **{**file_values, **_env_overrides()},
        api_token=os.environ.get("LBL_API_TOKEN"),
    )
