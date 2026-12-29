"""Self-contained GGUF header parser (stdlib only; M1 decision).

Reads the magic/version, every metadata KV (all standard value types including
arrays) and the tensor table (name, dims, type id, n_bytes). Tensor data is
never read or mapped, so a header-only parse cannot OOM even on a 15 GB file
(prior art: ``moe_sweep.read_gguf`` via gguf-py ``GGUFReader``).

Return shape mirrors the prior art — ``{"meta": {...}, "tensors": [...],
"sizes": {...}}`` where ``sizes`` maps tensor name -> bytes. ``tensors``
entries carry ``name/dims/type/n_bytes``. ``n_bytes`` is derived from tensor
offsets (gap between consecutive offsets; the last tensor runs to end of
file), which needs no quantization-size table; cross-checked against the
prior art's type-size computation on the real Qwen4 file in M1 acceptance
(A7, plan-m1).

Only GGUF version 3 is supported; other versions raise :class:`GGUFError`.
"""

from __future__ import annotations

import os
import struct
from typing import Any, BinaryIO

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
DEFAULT_ALIGNMENT = 32
MAX_STRING_LENGTH = 1024 * 1024 * 1024  # mirrors gguf-py's reader limit

# GGUF value-type ids (gguf-py GGUFValueType).
_VT_NAMES = {
    0: "UINT8", 1: "INT8", 2: "UINT16", 3: "INT16", 4: "UINT32", 5: "INT32",
    6: "FLOAT32", 7: "BOOL", 8: "STRING", 9: "ARRAY", 10: "UINT64",
    11: "INT64", 12: "FLOAT64",
}
_VT_SCALAR_FMT = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
    7: "<B", 10: "<Q", 11: "<q", 12: "<d",
}


class GGUFError(ValueError):
    """Malformed or unsupported GGUF input."""


class _Reader:
    """Sequential little-endian reader over an open binary file."""

    def __init__(self, fh: BinaryIO, file_size: int) -> None:
        self._fh = fh
        self._file_size = file_size
        self.pos = 0

    def read(self, n: int) -> bytes:
        if n < 0 or self.pos + n > self._file_size:
            raise GGUFError(
                f"truncated GGUF: wanted {n} bytes at offset {self.pos}, "
                f"file is {self._file_size} bytes"
            )
        data = self._fh.read(n)
        if len(data) != n:
            raise GGUFError(f"truncated GGUF: short read at offset {self.pos}")
        self.pos += n
        return data

    def unpack(self, fmt: str) -> Any:
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def u32(self) -> int:
        return self.unpack("<I")

    def u64(self) -> int:
        return self.unpack("<Q")

    def string(self) -> str:
        length = self.u64()
        if length > MAX_STRING_LENGTH:
            raise GGUFError(f"string length {length} exceeds cap {MAX_STRING_LENGTH}")
        raw = self.read(length)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GGUFError(f"invalid UTF-8 at offset {self.pos}: {exc}") from exc
        if "\0" in text:
            raise GGUFError("string contains a NUL byte")
        return text

    def value(self, vtype: int) -> Any:
        name = _VT_NAMES.get(vtype)
        if name is None:
            raise GGUFError(f"unknown GGUF value type {vtype}")
        if vtype == 8:  # STRING
            return self.string()
        if vtype == 9:  # ARRAY: u32 element type, u64 count, then elements
            elem_type = self.u32()
            if elem_type not in _VT_NAMES:
                raise GGUFError(f"unknown GGUF array element type {elem_type}")
            count = self.u64()
            if count > MAX_STRING_LENGTH:
                raise GGUFError(f"array length {count} exceeds cap {MAX_STRING_LENGTH}")
            return [self.value(elem_type) for _ in range(count)]
        value = self.unpack(_VT_SCALAR_FMT[vtype])
        return bool(value) if vtype == 7 else value


def _parse_tensor_info(reader: _Reader) -> dict[str, Any]:
    name = reader.string()
    n_dims = reader.u32()
    dims = [reader.u64() for _ in range(n_dims)]
    return {"name": name, "dims": dims, "type": reader.u32(), "offset": reader.u64()}


def read_gguf(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Parse one GGUF file's header. Never touches tensor data."""
    with open(path, "rb") as fh:
        file_size = os.fstat(fh.fileno()).st_size
        reader = _Reader(fh, file_size)

        magic = reader.read(4)
        if magic != GGUF_MAGIC:
            raise GGUFError(f"not a GGUF file (magic {magic!r}, expected {GGUF_MAGIC!r})")
        version = reader.u32()
        if version != GGUF_VERSION:
            raise GGUFError(
                f"unsupported GGUF version {version} (this parser supports version {GGUF_VERSION})"
            )

        tensor_count = reader.u64()
        kv_count = reader.u64()

        meta: dict[str, Any] = {}
        for _ in range(kv_count):
            key = reader.string()
            meta[key] = reader.value(reader.u32())

        infos = [_parse_tensor_info(reader) for _ in range(tensor_count)]

        alignment = meta.get("general.alignment", DEFAULT_ALIGNMENT)
        if not isinstance(alignment, int) or alignment < 1:
            raise GGUFError(f"invalid general.alignment {alignment!r}")
        data_start = (reader.pos + alignment - 1) // alignment * alignment
        if data_start > file_size:
            raise GGUFError("tensor data section starts past end of file")

        names = [t["name"] for t in infos]
        if len(set(names)) != len(names):
            dup = next(n for n in names if names.count(n) > 1)
            raise GGUFError(f"duplicate tensor name {dup!r}")
        offsets = [t["offset"] for t in infos]
        for i in range(1, len(offsets)):
            if offsets[i] < offsets[i - 1]:
                raise GGUFError(f"tensor offsets not monotonic at {names[i]!r}")

        sizes: dict[str, int] = {}
        for i, info in enumerate(infos):
            if i + 1 < len(offsets):
                n_bytes = offsets[i + 1] - offsets[i]
            else:  # last tensor runs to end of file
                n_bytes = file_size - data_start - offsets[i]
            if n_bytes < 0:
                raise GGUFError(f"tensor {info['name']!r} extends past end of file")
            sizes[info["name"]] = n_bytes

        tensors = [
            {"name": t["name"], "dims": t["dims"], "type": t["type"],
             "n_bytes": sizes[t["name"]]}
            for t in infos
        ]
        return {"meta": meta, "tensors": tensors, "sizes": sizes}