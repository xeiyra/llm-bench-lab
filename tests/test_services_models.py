"""Model inventory service tests: classification from metadata (not filename),
symlinked ngram tables, provided hashes, lazy sha256 (plan-m1 deliverables 3, 8).
"""

import hashlib
import os

import pytest

from fakes import (
    MMPROJ_META,
    MMPROJ_TENSORS,
    NGRAM_META,
    NGRAM_TENSORS,
    SHARD_META,
    SHARD_TENSORS,
    make_synthetic_model_dir,
    write_gguf,
)
from lbl.core import hostos
from lbl.core.model_facts import extract_facts
from lbl.gguf import read_gguf
from lbl.services.models import (
    classify_gguf,
    detect_quant,
    parse_sha256sums,
    resolve_sha256,
    scan_model_dir,
)


def _info(meta, tensors, path):
    write_gguf(path, meta, tensors)
    return read_gguf(path)


# Muse Glimmer model-26 finding: the dflash draft file is shard-shaped
# (*.block_count + blk.* tensors) but is a speculative-decoding assistant,
# never a shard of the main model.
DFLASH_META = {
    "general.architecture": "dflash",
    "general.type": "model",
    "general.tags": ["speculative-decoding", "dflash"],
    "dflash.block_count": 5,
    "dflash.attention.sliding_window": 2048,
}
DFLASH_TENSORS = [
    ("blk.0.attn_conv_proj.weight", [16, 16], 0, b"\0" * 1024),
]


def test_classify_shard_mmproj_ngram(tmp_path):
    shard = _info(SHARD_META, SHARD_TENSORS, tmp_path / "shard.gguf")
    mmproj = _info(MMPROJ_META, MMPROJ_TENSORS, tmp_path / "mmproj.gguf")
    ngram = _info(NGRAM_META, NGRAM_TENSORS, tmp_path / "ngram.gguf")
    other = _info({"general.architecture": "weird"}, [("x.weight", [4], 0, b"\0" * 16)],
                  tmp_path / "other.gguf")

    assert classify_gguf(shard) == "shard"
    assert classify_gguf(mmproj) == "mmproj"
    assert classify_gguf(ngram) == "ple_ngram"
    assert classify_gguf(other) == "other"


def test_classify_ignores_filename(tmp_path):
    # A ngram table named like a weight shard must NOT classify as a shard (P8).
    path = tmp_path / "model-00002-of-00002.gguf"
    info = _info(NGRAM_META, NGRAM_TENSORS, path)
    assert classify_gguf(info) == "ple_ngram"


def test_classify_draft_marker_rule(tmp_path):
    # Muse Glimmer model-26 finding: the dflash draft is shard-shaped but is a
    # speculative-decoding assistant -> "draft", never "shard". Either marker
    # alone fires the rule (tag without draft arch; arch without tag).
    dflash = _info(DFLASH_META, DFLASH_TENSORS, tmp_path / "dflash.gguf")
    assert classify_gguf(dflash) == "draft"
    tag_only = _info(
        {"general.architecture": "some-draft",
         "general.tags": ["speculative-decoding"],
         "some-draft.block_count": 2,
         "some-draft.attention.head_count_kv": 1},
        [("blk.0.attn_q.weight", [8, 8], 0, b"\0" * 256)],
        tmp_path / "tag-only.gguf")
    assert classify_gguf(tag_only) == "draft"
    arch_only = _info({"general.architecture": "dflash", "dflash.block_count": 5},
                      DFLASH_TENSORS, tmp_path / "arch-only.gguf")
    assert classify_gguf(arch_only) == "draft"
    # The main model's own tags never fire the rule (Muse main shard carries
    # general.tags = ['image-text-to-text']).
    main = _info({**SHARD_META, "general.tags": ["image-text-to-text"]},
                 SHARD_TENSORS, tmp_path / "main.gguf")
    assert classify_gguf(main) == "shard"


def test_scan_model_dir_draft_is_sidecar_not_shard(tmp_path):
    # Muse-shaped dir: main shard + dflash draft + mmproj. The draft lands in
    # sidecar_files with kind "draft"; shard_paths and file_size carry the main
    # shard only — the draft's bytes must never enter the estimate (model-26:
    # ~1.8 GiB of phantom weights per Muse estimate).
    model_dir = tmp_path / "muse-shaped"
    model_dir.mkdir()
    write_gguf(model_dir / "main.gguf", SHARD_META, SHARD_TENSORS)
    write_gguf(model_dir / "dflash-draft.gguf", DFLASH_META, DFLASH_TENSORS)
    write_gguf(model_dir / "mmproj.gguf", MMPROJ_META, MMPROJ_TENSORS)

    row = scan_model_dir(model_dir)
    assert row is not None
    assert row["shard_paths"] == [str(model_dir / "main.gguf")]
    assert row["file_size"] == (model_dir / "main.gguf").stat().st_size
    kinds = {s["kind"]: s for s in row["sidecar_files"]}
    assert set(kinds) == {"mmproj", "draft"}
    assert kinds["draft"]["path"] == str(model_dir / "dflash-draft.gguf")
    assert kinds["draft"]["bytes"] == (model_dir / "dflash-draft.gguf").stat().st_size


def test_extract_facts_sliding_window_keys(tmp_path):
    # ISWA facts (Muse Glimmer): sliding_window + the per-layer SWA pattern are
    # exposed for the placement estimator; models without them get None (the
    # estimator then keeps the dense estimate byte-identical).
    meta = {**SHARD_META,
            "testarch.attention.sliding_window": 2048,
            "testarch.attention.sliding_window_pattern": [True, False]}
    facts = extract_facts(_info(meta, SHARD_TENSORS, tmp_path / "swa.gguf"))
    assert facts["sliding_window"] == 2048
    assert facts["sliding_window_pattern"] == [True, False]
    plain = extract_facts(_info(SHARD_META, SHARD_TENSORS, tmp_path / "plain.gguf"))
    assert plain["sliding_window"] is None
    assert plain["sliding_window_pattern"] is None


def test_extract_facts(tmp_path):
    info = _info(SHARD_META, SHARD_TENSORS, tmp_path / "shard.gguf")
    facts = extract_facts(info)
    assert facts["arch"] == "testarch"
    assert facts["n_layer"] == 2
    assert facts["n_expert"] == 8
    assert facts["n_expert_used"] == 2
    assert facts["n_ctx_train"] == 4096
    assert facts["kv_elems_per_token"] == 2 * (2 * 128 + 2 * 128)
    assert facts["param_count"] == 256 * 100 + 256 * 256 + 512 * 256 + 512 * 256
    assert facts["weights_bytes"] == 256 * 100 * 4 + 1024 + 512 + 512
    assert facts["moe_bytes_total"] == 512 + 512
    assert facts["is_moe"] is True
    assert facts["ple_ngram"] == 3


def test_extract_facts_per_layer_head_count_kv(tmp_path):
    # Per-layer head_count_kv array (hybrid architectures, e.g. gemma4):
    # kv_elems_per_token sums per layer. The old scalar arithmetic repeated the
    # list instead and leaked a multi-million-element array into metadata.
    meta = {**SHARD_META, "testarch.attention.head_count_kv": [2, 1]}
    facts = extract_facts(_info(meta, SHARD_TENSORS, tmp_path / "shard.gguf"))
    assert facts["head_count_kv"] == [2, 1]
    assert facts["kv_elems_per_token"] == (2 + 1) * (128 + 128)


def test_detect_quant_filename_fallback():
    assert detect_quant("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002") == "IQ3_XXS"
    assert detect_quant("testmodel-Q2_K_XL") == "Q2_K_XL"
    assert detect_quant("plain-model") is None


def test_parse_sha256sums():
    digest_a = "a" * 64
    digest_b = "b" * 64
    parsed = parse_sha256sums(
        f"{digest_a}  one.gguf\n"
        f"{digest_b}  *two.gguf\n"  # coreutils binary-mode marker
        "\n"
        "garbage line\n"
        "deadbeef  too-short.gguf\n"  # digest not 64 hex
    )
    assert parsed == {"one.gguf": digest_a, "two.gguf": digest_b}


def test_scan_model_dir_symlinked_ngram_not_a_shard(tmp_path, needs_links):
    model_dir = make_synthetic_model_dir(tmp_path / "testmodel-Q2_K_XL")

    row = scan_model_dir(model_dir)
    assert row is not None
    assert row["path"] == str(model_dir)
    # the -00002-of-00002 symlink resolves to the ngram table: a sidecar, never a shard
    assert row["shard_paths"] == [str(model_dir / "m-00001-of-00002.gguf")]
    kinds = {s["kind"]: s for s in row["sidecar_files"]}
    assert set(kinds) == {"mmproj", "ple_ngram"}
    ple = kinds["ple_ngram"]
    assert ple["path"] == str(model_dir / "m-00002-of-00002.gguf")
    assert ple["bytes"] == (model_dir / "ngram" / "table.gguf").stat().st_size
    assert kinds["mmproj"]["bytes"] == (model_dir / "mmproj.gguf").stat().st_size
    assert row["file_size"] == (model_dir / "m-00001-of-00002.gguf").stat().st_size

    assert row["arch"] == "testarch"
    assert row["quant"] == "Q2_K_XL"
    assert row["metadata"]["quant_source"] == "filename"
    assert row["is_moe"] is True
    assert row["n_expert"] == 8
    assert row["n_ctx_train"] == 4096

    # provided hashes match SHA256SUMS, including via the symlink's resolved path
    provided = row["metadata"]["provided_hashes"]
    assert len(provided) == 3
    shard_digest = hashlib.sha256(
        (model_dir / "m-00001-of-00002.gguf").read_bytes()
    ).hexdigest()
    assert provided["m-00001-of-00002.gguf"] == shard_digest
    assert ple["sha256"] == provided["ngram/table.gguf"]
    assert kinds["mmproj"]["sha256"] == provided["mmproj.gguf"]
    # tokenizer arrays never land in the stored metadata
    assert not any(k.startswith("tokenizer.") for k in row["metadata"]["gguf_meta"])


def test_provided_hash_of_a_file_in_a_subfolder(tmp_path):
    # SHA256SUMS uses / on every system; os.path.relpath gives \\ on Windows.
    digest = "a" * 64
    row = {"path": str(tmp_path), "shard_paths": [str(tmp_path / "sub" / "m.gguf")],
           "metadata": {"provided_hashes": {"sub/m.gguf": digest}}}
    assert resolve_sha256(row) == (digest, "provided")


@pytest.mark.skipif(not hostos.IS_WINDOWS, reason="only Windows has drives")
def test_scan_survives_a_link_to_another_drive(tmp_path, monkeypatch):
    model_dir = make_synthetic_model_dir(tmp_path / "m", with_sums=False)
    real_file = str(model_dir / "mmproj.gguf")
    other = "B:" if not real_file.upper().startswith("B:") else "A:"
    relpath = os.path.relpath

    def elsewhere(path, start):
        return relpath(other + "\\x.gguf" if str(path).endswith("mmproj.gguf") else path, start)

    monkeypatch.setattr(os.path, "relpath", elsewhere)
    row = scan_model_dir(model_dir)
    assert [s["sha256"] for s in row["sidecar_files"] if s["kind"] == "mmproj"] == [None]


def test_scan_model_dir_without_sums(tmp_path):
    model_dir = make_synthetic_model_dir(tmp_path / "nosums", with_sums=False)
    row = scan_model_dir(model_dir)
    assert row["metadata"]["provided_hashes"] == {}
    assert all(s["sha256"] is None for s in row["sidecar_files"])


def test_scan_model_dir_skips_unreadable_and_empty(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "notes.md").write_text("no models here")
    assert scan_model_dir(empty) is None

    junk = tmp_path / "junk"
    junk.mkdir()
    (junk / "corrupt.gguf").write_bytes(b"not a gguf at all")
    assert scan_model_dir(junk) is None

    only_ngram = tmp_path / "only-ngram"
    only_ngram.mkdir()
    write_gguf(only_ngram / "table.gguf", NGRAM_META, NGRAM_TENSORS)
    assert scan_model_dir(only_ngram) is None  # no weight shard: not a model


def test_resolve_sha256_provided_computed_cached(tmp_path):
    model_dir = make_synthetic_model_dir(tmp_path / "hashmodel")
    row = scan_model_dir(model_dir)

    sha, source = resolve_sha256(row)
    assert source == "provided"
    assert sha == row["metadata"]["provided_hashes"]["m-00001-of-00002.gguf"]

    row["sha256"] = sha
    assert resolve_sha256(row) == (sha, "cached")

    no_sums = make_synthetic_model_dir(tmp_path / "hashmodel2", with_sums=False)
    row2 = scan_model_dir(no_sums)
    sha2, source2 = resolve_sha256(row2)
    assert source2 == "computed"
    assert sha2 == hashlib.sha256(
        (no_sums / "m-00001-of-00002.gguf").read_bytes()
    ).hexdigest()

    with pytest.raises(ValueError):
        resolve_sha256({"shard_paths": [], "metadata": {}})