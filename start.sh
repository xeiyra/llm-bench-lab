#!/bin/sh
# Start llm-bench-lab and open it in the browser. Stop it with Ctrl+C.
# ./start.sh --help shows the options (src/lbl/launch.py, shared with start.ps1).
set -eu
cd "$(dirname "$0")"

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

command -v uv >/dev/null 2>&1 || fail "uv is not installed. See README.md."
[ -x .venv/bin/python ] || fail "Not installed yet. Run ./install.sh first."
exec uv run --no-dev --frozen python -m lbl.launch "$@"
