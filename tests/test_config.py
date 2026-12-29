from pathlib import Path

from lbl.config import load_config


def test_defaults(tmp_path):
    cfg = load_config(tmp_path / "missing.toml")
    assert cfg.bind_host == "127.0.0.1"
    assert cfg.bind_port == 8310
    assert cfg.data_dir == Path("data")
    assert cfg.engines_dir == Path.home() / "llama.cpp"
    assert cfg.model_roots == [Path.home() / "models"]
    assert cfg.default_build == ""  # automatic
    assert cfg.default_devices == []
    assert cfg.gpu_device_id == ""
    assert cfg.vram_reserve_mb == 512
    assert cfg.ram_reserve_mb == 6144
    assert cfg.ram_free_floor_mb == 1024
    assert cfg.server_start_timeout_s == 300
    assert cfg.trial_log_cap_mb == 20
    assert cfg.output_capture_cap_mb == 2
    assert cfg.llamaswap_config is None


def test_toml_overrides(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        'bind_port = 9100\n'
        'default_devices = ["ROCm1"]\n'
        'vram_reserve_mb = 256\n'
    )
    cfg = load_config(path)
    assert cfg.bind_port == 9100
    assert cfg.default_devices == ["ROCm1"]
    assert cfg.vram_reserve_mb == 256


def test_env_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("LBL_BIND_PORT", "8321")
    monkeypatch.setenv("LBL_DEFAULT_DEVICES", "ROCm0,ROCm1")
    monkeypatch.setenv("LBL_RAM_RESERVE_MB", "4096")
    cfg = load_config(tmp_path / "missing.toml")
    assert cfg.bind_port == 8321
    assert cfg.default_devices == ["ROCm0", "ROCm1"]
    assert cfg.ram_reserve_mb == 4096


def test_env_beats_toml(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text("bind_port = 9100\n")
    monkeypatch.setenv("LBL_BIND_PORT", "8321")
    assert load_config(path).bind_port == 8321


def test_api_token_is_env_only(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text('api_token = "secret-from-file"\n')
    assert load_config(path).api_token is None
    monkeypatch.setenv("LBL_API_TOKEN", "secret-from-env")
    assert load_config(path).api_token == "secret-from-env"


def test_public_summary_has_no_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("LBL_API_TOKEN", "secret")
    summary = load_config(tmp_path / "missing.toml").public_summary()
    assert "api_token" not in summary
    assert summary["default_build"] == ""


def test_home_is_expanded_and_empty_llamaswap_is_unset(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('engines_dir = "~/engines"\nmodel_roots = ["~/m"]\nllamaswap_config = ""\n')
    cfg = load_config(path)
    assert cfg.engines_dir == Path.home() / "engines"
    assert cfg.model_roots == [Path.home() / "m"]
    assert cfg.llamaswap_config is None


def test_example_config_loads_as_the_defaults():
    example = Path(__file__).resolve().parent.parent / "config.example.toml"
    assert load_config(example) == load_config(example.with_name("missing.toml"))
