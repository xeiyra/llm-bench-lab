"""llama-swap config reader (plan-simple-mode phase 2, D3).

Read-only view of a llama-swap config: expand ``${macro}`` references (nested,
model-level macros override the global ones, llama-swap semantics), split a
model's command into the settings the lab knows (canonical keys, SPEC §5.2
spellings from ``core.capability.CANONICAL_FLAGS``) and other arguments kept
verbatim, and render the entry back with changed settings. The lab never writes
this file; the config path is the optional ``llamaswap_config`` config key.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

import yaml

from ..core import hostos
from ..core.capability import CANONICAL_FLAGS
from ..llamacpp import NEGATIONS, RUNNER_OWNED, format_setting

# llama-swap built-ins are substituted at launch time, never by the reader, so
# they stay verbatim in the expanded command.
BUILTIN_MACROS = frozenset({"PORT", "MODEL_ID", "PID"})

_MACRO_RE = re.compile(r"\$\{([A-Za-z0-9_-]+)\}")
_BUILTIN_RE = re.compile(r"\$\{(?:PORT|MODEL_ID|PID)\}")

# llama-server spellings the capability table does not list (b13385 help).
_ALIASES = {"-md": "spec_draft_model", "--model-draft": "spec_draft_model"}
# Keys llama-server also accepts without a value (``-fa`` alone means on).
_OPTIONAL_VALUE = frozenset({"flash_attn", "fit", "reasoning"})

# Arguments of a command that never belong in a measurement: what the lab's
# runner sets itself, and what would lock it out of its own server.
_OWNED_WITH_VALUE = frozenset({"-m", "--model", "--port", "--host", "--api-key",
                               "--api-key-file", "--ssl-key-file", "--ssl-cert-file",
                               "--api-prefix"})
_OWNED_ALONE = frozenset(flag for key in RUNNER_OWNED
                         for flag in CANONICAL_FLAGS.get(key, {}).get("llama-server", []))

# Flag spelling -> (canonical key, takes_value, is_negation), from the same
# table the capability inventory parses (SPEC §5.2). Runner-owned flags are
# never settings. Valueless keys are the flagpair keys (NEGATIONS): their on
# spelling carries no value; their negation spelling reads False.
_VALUELESS_KEYS = frozenset(NEGATIONS)
_FLAG_MAP: dict[str, tuple[str, bool, bool]] = {}
for _key, _per_tool in CANONICAL_FLAGS.items():
    if _key in RUNNER_OWNED:
        continue
    for _flag in _per_tool.get("llama-server", []):
        _FLAG_MAP[_flag] = (_key, _key not in _VALUELESS_KEYS, False)
for _key, _negations in NEGATIONS.items():
    _flag = _negations.get("llama-server")
    if _flag:
        _FLAG_MAP[_flag] = (_key, False, True)
for _flag, _key in _ALIASES.items():
    _FLAG_MAP[_flag] = (_key, True, False)


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a llama-swap YAML config -> dict. Raises on an unreadable file,
    invalid YAML or a non-mapping top level. Read-only: the lab never writes."""
    with Path(path).open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise ValueError("llama-swap config top level is not a mapping")
    return config


def expand_macros(text: str, macros: dict[str, Any]) -> str:
    """Resolve ``${name}`` references to a fixed point (nested macros).

    Undefined names and the built-ins (:data:`BUILTIN_MACROS`) stay verbatim;
    non-string macro values render as strings (bools as ``true``/``false``).
    A reference cycle raises ValueError instead of looping forever."""

    def _render(value: Any) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)

    current = text
    for _ in range(len(macros) + 1):
        replaced = _MACRO_RE.sub(
            lambda m: _render(macros[m.group(1)])
            if m.group(1) in macros else m.group(0),
            current,
        )
        if replaced == current:
            return current
        current = replaced
    raise ValueError("macro expansion did not converge (cycle in macros)")


def expand_cmd(entry: dict[str, Any], config: dict[str, Any]) -> str:
    """One model entry -> its command line with macros expanded. Model-level
    macros override the global ones (llama-swap semantics). Comment lines and
    line continuations are removed, as llama-swap does before running it."""
    if not isinstance(entry, dict):
        raise ValueError("model entry is not a mapping")
    cmd = entry.get("cmd")
    if not isinstance(cmd, str):
        raise ValueError("model entry has no cmd string")
    macros = {**(config.get("macros") or {}), **(entry.get("macros") or {})}
    lines = expand_macros(cmd, macros).splitlines(keepends=True)
    kept = "".join(line for line in lines if not line.lstrip().startswith("#"))
    return kept.replace("\\\n", " ")


def split_command(text: str) -> dict[str, Any]:
    """``{tokens, settings, other, spans, occurrences}`` for one command line.

    ``settings``: canonical key -> value string (True for a valueless flag
    present, False for its negation). ``other``: every other token, kept as
    it is (binary, ``-m`` and its path, ``--port`` and built-ins). ``spans``:
    key -> (start, end) token indices the setting occupies, for in-place
    re-rendering (the last one wins, as in llama.cpp); ``occurrences`` has
    every one, for removal. A value-taking flag with no following token stays
    in ``other`` (it cannot be read as a setting)."""
    tokens = hostos.split_command_line(text)
    settings: dict[str, Any] = {}
    other: list[str] = []
    spans: dict[str, tuple[int, int]] = {}
    occurrences: dict[str, list[tuple[int, int]]] = {}

    def record(key: str, value: Any, start: int, end: int) -> None:
        settings[key] = value
        spans[key] = (start, end)
        occurrences.setdefault(key, []).append((start, end))

    i = 0
    while i < len(tokens):
        token = tokens[i]
        mapped = _FLAG_MAP.get(token)
        if mapped is not None:
            key, takes_value, is_negation = mapped
            if is_negation:
                record(key, False, i, i + 1)
                i += 1
                continue
            if key in _OPTIONAL_VALUE and (i + 1 >= len(tokens) or tokens[i + 1].startswith("-")):
                record(key, "on", i, i + 1)
                i += 1
                continue
            if takes_value:
                if i + 1 >= len(tokens):
                    other.append(token)  # no value token: kept as it is
                    i += 1
                    continue
                record(key, tokens[i + 1], i, i + 2)
                i += 2
                continue
            record(key, True, i, i + 1)
            i += 1
            continue
        if "=" in token:
            flag_part, value_part = token.split("=", 1)
            mapped = _FLAG_MAP.get(flag_part)
            if mapped is not None and mapped[1]:
                record(mapped[0], value_part, i, i + 1)
                i += 1
                continue
        other.append(token)
        i += 1
    return {"tokens": tokens, "settings": settings, "other": other, "spans": spans,
            "occurrences": occurrences}


def model_path(parsed: dict[str, Any]) -> str | None:
    """The file behind ``-m``/``--model``; None when the command names none."""
    other = parsed["other"]
    path = None
    for i, token in enumerate(other):
        flag, eq, value = token.partition("=")
        if flag in ("-m", "--model"):
            path = value if eq else (other[i + 1] if i + 1 < len(other) else None)
    return path


def unknown_args(parsed: dict[str, Any]) -> list[str]:
    """The arguments a measurement must pass on unchanged (``extra_args``):
    ``other`` without the program, the model file, what the runner sets itself,
    access-key/TLS options and llama-swap's built-ins (with their flag)."""
    other = parsed["other"][1:]
    kept: list[str] = []
    i = 0
    while i < len(other):
        token = other[i]
        flag, eq, _value = token.partition("=")
        if flag in _OWNED_WITH_VALUE:
            i += 1 if eq else 2
            continue
        if _BUILTIN_RE.search(token):
            if kept and kept[-1].startswith("-") and not token.startswith("-"):
                kept.pop()
        elif flag not in _OWNED_ALONE:
            kept.append(token)
        i += 1
    return kept


def _replacement(parsed: dict[str, Any], key: str, value: Any) -> list[str]:
    """New tokens for a setting the command already carries.

    An in-place value swap keeps the command's own flag spelling (a llama-swap
    entry may use any canonical spelling); only the value changes. Anything
    else (valueless flag toggled, ``--flag=value`` form) uses the canonical
    fragment from ``llamacpp.format_setting``."""
    start, end = parsed["spans"][key]
    fragment = format_setting(key, "llama-server", value)
    span_tokens = parsed["tokens"][start:end]
    if len(span_tokens) == 2 and len(fragment) == 2:
        return [span_tokens[0], fragment[1]]
    if len(span_tokens) == 1 and "=" in span_tokens[0] and len(fragment) == 2:
        flag_part = span_tokens[0].split("=", 1)[0]
        return [f"{flag_part}={fragment[1]}"]
    return fragment


def quote(token: str) -> str:
    """Quote a token only when it would not survive being split as it is."""
    try:
        return (token if hostos.split_command_line(token) == [token]
                else hostos.quote_for_command_line(token))
    except ValueError:  # a lone quote or a trailing backslash
        return hostos.quote_for_command_line(token)


def render_entry(parsed: dict[str, Any], changes: dict[str, Any],
                 remove: Iterable[str] = ()) -> str:
    """:func:`render_tokens` as one command line."""
    return " ".join(quote(token) for token in render_tokens(parsed, changes, remove))


def render_tokens(parsed: dict[str, Any], changes: dict[str, Any],
                  remove: Iterable[str] = ()) -> list[str]:
    """Re-render a parsed entry with ``changes`` applied, unquoted.

    Untouched arguments keep their value; a changed setting keeps its position
    and flag spelling; settings the command does not carry are appended via
    ``llamacpp.format_setting``; ``None`` values are skipped. Keys in
    ``remove`` disappear, every occurrence and spelling of them."""
    tokens = list(parsed["tokens"])
    spans = parsed["spans"]
    dropped = {start: end for key in remove
               for start, end in parsed["occurrences"].get(key, [])}
    starts = {start: key for key, (start, _end) in spans.items()}
    out: list[str] = []
    i = 0
    while i < len(tokens):
        if i in dropped:
            i = dropped[i]
            continue
        key = starts.get(i)
        if key is None:
            out.append(tokens[i])
            i += 1
            continue
        _start, end = spans[key]
        if key in changes and changes[key] is not None:
            out.extend(_replacement(parsed, key, changes[key]))
        else:
            out.extend(tokens[_start:end])
        i = end
    for key, value in changes.items():
        if value is None or key in spans:
            continue
        out.extend(format_setting(key, "llama-server", value))
    return out
