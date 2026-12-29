"""Unit tests for the stdlib GGUF header parser (plan-m1 deliverable 1)."""

from pathlib import Path

import pytest

from fakes import write_gguf
from lbl.gguf import GGUFError, read_gguf

META = {
    "general.architecture": "testarch",
    "testarch.block_count": 2,
    "testarch.context_length": 4096,
    "general.sampling.temp": 1.0,
    "general.tags": ["image-text-to-text"],
    "testarch.compress_ratios": [0, 4, 0, 4],
    "testarch.flag": True,
}
TENSORS = [
    ("token_embd.weight", [256, 100], 0, b"\0" * (256 * 100 * 4)),
    ("blk.0.attn_q.weight", [256, 256], 14, b"\1" * 1024),
    ("blk.1.ffn_up_exps.weight", [512, 256], 14, b"\2" * 512),
]


def test_roundtrip_meta_tensors_sizes(tmp_path):
    path = write_gguf(tmp_path / "m.gguf", META, TENSORS)
    info = read_gguf(path)

    assert info["meta"] == META
    assert [t["name"] for t in info["tensors"]] == [name for name, _, _, _ in TENSORS]
    assert info["tensors"][0]["dims"] == [256, 100]
    assert info["tensors"][0]["type"] == 0
    assert info["sizes"] == {
        "token_embd.weight": 256 * 100 * 4,
        "blk.0.attn_q.weight": 1024,
        "blk.1.ffn_up_exps.weight": 512,
    }
    assert sum(info["sizes"].values()) == 256 * 100 * 4 + 1024 + 512


def test_no_tensors(tmp_path):
    path = write_gguf(tmp_path / "empty.gguf", {"general.architecture": "testarch"}, [])
    info = read_gguf(path)
    assert info["tensors"] == []
    assert info["sizes"] == {}


def test_alignment_from_metadata(tmp_path):
    meta = dict(META, **{"general.alignment": 64})
    path = write_gguf(tmp_path / "aligned.gguf", meta, TENSORS, alignment=64)
    info = read_gguf(path)
    assert info["sizes"]["token_embd.weight"] == 256 * 100 * 4


def test_bad_magic(tmp_path):
    path = tmp_path / "not.gguf"
    path.write_bytes(b"XGUF" + b"\0" * 64)
    with pytest.raises(GGUFError, match="not a GGUF"):
        read_gguf(path)


def test_unsupported_version(tmp_path):
    path = write_gguf(tmp_path / "v4.gguf", META, TENSORS, version=4)
    with pytest.raises(GGUFError, match="unsupported GGUF version 4"):
        read_gguf(path)


def test_truncated_file(tmp_path):
    path = write_gguf(tmp_path / "m.gguf", META, TENSORS)
    data = Path(path).read_bytes()
    Path(path).write_bytes(data[:12])  # cut inside the header
    with pytest.raises(GGUFError, match="truncated"):
        read_gguf(path)


def test_duplicate_tensor_name(tmp_path):
    path = write_gguf(tmp_path / "dup.gguf", META, TENSORS + [TENSORS[0]])
    with pytest.raises(GGUFError, match="duplicate tensor"):
        read_gguf(path)


def test_missing_file(tmp_path):
    with pytest.raises(OSError):
        read_gguf(tmp_path / "absent.gguf")