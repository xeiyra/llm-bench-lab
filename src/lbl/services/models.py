"""Model inventory service (plan-m1 deliverable 3).

Scans model dirs, reads each ``*.gguf`` header (never tensor data, so scans
cannot OOM) and classifies files from metadata, never filenames (plan-m1 P8):

- **mmproj**: ``general.architecture=clip`` / ``clip.projector_type`` /
  ``general.type=mmproj`` / ``v.blk.*`` tensors;
- **draft**: ``general.tags`` carries ``speculative-decoding`` or the
  architecture is in :data:`DRAFT_ARCHES` — speculative-decoding assistant
  files (e.g. Muse Glimmer's ``dflash`` draft, model 26) look exactly like a
  shard (``*.block_count`` + ``blk.*`` tensors) but load only via
  ``--model-draft``, so they are sidecars, never shards;
- **ple_ngram**: exactly one tensor ``per_layer_token_embd.weight``, no
  ``*.block_count``, no architecture — this is why a ``-000NN-of-000NN``
  symlink to an n-gram table is NOT a shard;
- **shard**: ``*.block_count`` + ``blk.*`` weight tensors (incl. experts);
- anything else: ``other``.

Quant is metadata-first with a filename fallback; ``general.file_type`` is an
enum int with no mapping verifiable in the engines checkout (SPEC 0.4), so it
is recorded raw in metadata and never decoded. Provided ``SHA256SUMS`` hashes
are recorded at scan time; actual sha256 is computed lazily, main file first
(:func:`resolve_sha256`). No automatic hashing of sidecar tables.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

from ..core.model_facts import BLK_TENSOR_RE, extract_facts
from ..gguf import GGUFError, read_gguf

SIDECAR_KIND_ORDER = ("mmproj", "ple_ngram", "draft", "other")
NGRAM_TENSOR = "per_layer_token_embd.weight"
# Draft marker rule (plan-m1 deliverable 3; Muse Glimmer model-26 finding):
# ``general.tags`` carries llama.cpp's speculative-decoding role marker, or the
# architecture is a known draft architecture. ``dflash`` (Muse Glimmer's
# assistant draft) carries both markers; either one alone classifies ``draft``.
DRAFT_TAG = "speculative-decoding"
DRAFT_ARCHES = frozenset({"dflash"})
# Known quantization tokens for the filename fallback (e.g. IQ3_XXS, Q2_K_XL).
QUANT_RE = re.compile(
    r"IQ\d+_[A-Za-z0-9_]+|Q\d+_K(?:_[A-Za-z0-9]+)?|Q\d+_\d(?:_[A-Za-z0-9]+)?"
    r"|TQ\d+_\d|BPQ\d+|BF16|F16|F32"
)
SHA256SUMS_NAME = "SHA256SUMS"
HASH_CHUNK_BYTES = 8 * 1024 * 1024
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def classify_gguf(info: dict[str, Any]) -> str:
    """shard | mmproj | ple_ngram | draft | other — from metadata and tensor
    names only.

    Draft marker rule (plan-m1 deliverable 3; Muse Glimmer model-26 finding):
    ``general.tags`` carries ``DRAFT_TAG`` (``speculative-decoding``, llama.cpp's
    role marker for speculative-decoding assistant files) or the architecture is
    in :data:`DRAFT_ARCHES`. Either marker alone classifies ``draft`` — a draft
    file looks exactly like a shard (``*.block_count`` + ``blk.*`` tensors), so
    the check must precede the shard branch. The main Muse shard carries
    ``general.tags = ['image-text-to-text']``, so the tag never fires on it."""
    meta = info["meta"]
    names = {t["name"] for t in info["tensors"]}
    arch = meta.get("general.architecture")
    if (
        arch == "clip"
        or "clip.projector_type" in meta
        or meta.get("general.type") == "mmproj"
        or any(n.startswith("v.blk.") for n in names)
    ):
        return "mmproj"
    tags = meta.get("general.tags")
    if (isinstance(tags, (list, tuple)) and DRAFT_TAG in tags) or arch in DRAFT_ARCHES:
        return "draft"
    if (
        names == {NGRAM_TENSOR}
        and arch is None
        and not any(k.endswith(".block_count") for k in meta)
    ):
        return "ple_ngram"
    has_blocks = any(
        k.endswith(".block_count") and k != "GGUF.block_count" for k in meta
    )
    if has_blocks and any(BLK_TENSOR_RE.match(n) for n in names):
        return "shard"
    return "other"


def detect_quant(text: str) -> str | None:
    """Filename-fallback quant token (first match in ``text``)."""
    match = QUANT_RE.search(text)
    return match.group(0) if match else None


def parse_sha256sums(text: str) -> dict[str, str]:
    """Coreutils-style ``SHA256SUMS`` text -> {relative path: lowercase digest}.

    A line counts only when it carries a 64-hex digest; blank, junk and
    truncated lines are skipped rather than stored as bogus hashes."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest, relpath = parts
        relpath = relpath.lstrip("*")  # coreutils binary-mode marker
        if not relpath or not _SHA256_HEX_RE.match(digest):
            continue
        out[relpath] = digest.lower()
    return out


def read_provided_hashes(model_dir: Path) -> dict[str, str]:
    """Hashes from ``SHA256SUMS`` beside the model, when present."""
    sums_path = model_dir / SHA256SUMS_NAME
    if not sums_path.is_file():
        return {}
    try:
        text = sums_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    return parse_sha256sums(text)


def compute_sha256(path: str | Path, chunk_bytes: int = HASH_CHUNK_BYTES) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sums_name(path: str, model_dir: str | Path) -> str | None:
    """``path`` as SHA256SUMS spells it: relative to the model dir, with ``/`` on
    every system. None when it is on another Windows drive."""
    try:
        return os.path.relpath(path, model_dir).replace(os.sep, "/")
    except ValueError:
        return None


def scan_model_dir(dir_path: str | Path) -> dict[str, Any] | None:
    """One model row for a directory; None when it holds no readable GGUF shard."""
    model_dir = Path(dir_path).resolve()
    provided = read_provided_hashes(model_dir)

    shard_paths: list[str] = []
    sidecars: list[dict[str, Any]] = []
    shard_infos: list[dict[str, Any]] = []
    shard_sizes: list[int] = []

    try:
        entries = sorted(os.scandir(model_dir), key=lambda e: e.name)
    except OSError:
        return None

    for entry in entries:
        if not entry.name.endswith(".gguf") or entry.is_dir(follow_symlinks=True):
            continue
        real = os.path.realpath(entry.path)
        try:
            info = read_gguf(real)
        except (GGUFError, OSError):
            continue  # not a readable GGUF; skip, never fail the whole scan
        kind = classify_gguf(info)
        size = entry.stat().st_size  # follows symlinks: real file bytes
        if kind == "shard":
            shard_paths.append(str(entry.path))
            shard_infos.append(info)
            shard_sizes.append(size)
        else:
            sha = provided.get(entry.name) or provided.get(_sums_name(real, model_dir))
            sidecars.append({"path": str(entry.path), "kind": kind, "bytes": size,
                             "sha256": sha})

    if not shard_paths:
        return None  # no weight shard: not a model (e.g. a lone n-gram table)

    sidecars.sort(key=lambda s: (SIDECAR_KIND_ORDER.index(s["kind"]), s["path"]))
    facts = extract_facts(shard_infos[0])
    # metadata-first: no quant key is verifiable in current GGUFs (general.file_type
    # is an unmapped enum int, SPEC 0.4), so the filename fallback decides.
    quant = detect_quant(shard_paths[0]) or detect_quant(model_dir.name)
    quant_source = "filename" if quant else None

    metadata: dict[str, Any] = {
        "quant": quant,
        "quant_source": quant_source,
        "provided_hashes": provided,
        "facts": facts,
        # Non-tokenizer metadata of the main shard (tokenizer arrays are huge
        # and never stored); general.file_type kept raw (enum unverified).
        "gguf_meta": {
            k: v for k, v in shard_infos[0]["meta"].items() if not k.startswith("tokenizer.")
        },
    }
    return {
        "path": str(model_dir),
        "shard_paths": shard_paths,
        "sidecar_files": sidecars,
        "file_size": sum(shard_sizes),
        "sha256": None,
        "arch": facts["arch"],
        "quant": quant,
        "param_count": facts["param_count"],
        "is_moe": facts["is_moe"],
        "n_expert": facts["n_expert"],
        "n_expert_used": facts["n_expert_used"],
        "n_ctx_train": facts["n_ctx_train"],
        "metadata": metadata,
    }


def scan_roots(roots: list[str | Path]) -> list[dict[str, Any]]:
    """Scan roots: a dir holding ``*.gguf`` entries is a model dir; otherwise
    walk it (hidden dirs skipped) and scan every dir that holds one. Model
    dirs are never descended into (a ``ngram/`` subdir is not a model)."""
    rows: list[dict[str, Any]] = []
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        if any(e.name.endswith(".gguf") and e.is_file(follow_symlinks=True)
               for e in os.scandir(root)):
            row = scan_model_dir(root)
            if row is not None:
                rows.append(row)
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            if not any(f.endswith(".gguf") for f in filenames):
                continue
            row = scan_model_dir(dirpath)
            if row is not None:
                rows.append(row)
            dirnames.clear()  # model dir: do not descend
    return rows


def resolve_sha256(row: dict[str, Any]) -> tuple[str, str]:
    """Ensure the model's sha256: cached -> provided (main file first) -> computed."""
    if row.get("sha256"):
        return row["sha256"], "cached"
    shard_paths = row.get("shard_paths") or []
    if not shard_paths:
        raise ValueError("model has no shard files to hash")
    main = shard_paths[0]
    provided = (row.get("metadata") or {}).get("provided_hashes") or {}
    candidates = [Path(main).name, _sums_name(os.path.realpath(main), row["path"])]
    for candidate in candidates:
        if candidate in provided:
            return provided[candidate], "provided"
    return compute_sha256(main), "computed"