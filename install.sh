#!/bin/sh
# Set up llm-bench-lab in this folder: get the Python packages, ask where
# llama.cpp and the models are, and write config.toml.
set -eu
cd "$(dirname "$0")"

usage() {
    cat <<'EOF'
Usage: ./install.sh [--llama FOLDER] [--models FOLDER] [--llama-swap FILE]

It asks for whatever is not given. The same three can be set as
LBL_ENGINES_DIR, LBL_MODEL_ROOTS and LBL_LLAMASWAP_CONFIG.
EOF
}

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

llama=${LBL_ENGINES_DIR:-}
models=${LBL_MODEL_ROOTS:-}
swap=${LBL_LLAMASWAP_CONFIG:-}
while [ $# -gt 0 ]; do
    case $1 in
        --llama) [ $# -ge 2 ] || fail "--llama needs a folder."; llama=$2; shift 2 ;;
        --models) [ $# -ge 2 ] || fail "--models needs a folder."; models=$2; shift 2 ;;
        --llama-swap) [ $# -ge 2 ] || fail "--llama-swap needs a file."; swap=$2; shift 2 ;;
        -h | --help) usage; exit 0 ;;
        *) usage >&2; fail "Unknown option: $1" ;;
    esac
done

[ "$(uname -s)" = Linux ] || fail "llm-bench-lab runs on Linux only."
command -v uv >/dev/null 2>&1 || fail "uv is not installed. It gets Python and the packages this app needs.
Install it as described at https://docs.astral.sh/uv/getting-started/installation/
then run ./install.sh again."

echo "Getting the Python packages..."
uv sync --no-dev --frozen || fail "uv could not install the packages; see its messages above."

# Keep settings that are already there unless the person says otherwise.
if [ -e config.toml ]; then
    replace=
    if [ -z "$llama" ] || [ -z "$models" ]; then
        printf 'config.toml already exists. Replace it? [y/N] '
        read -r replace || replace=
    fi
    case $replace in
        [Yy] | [Yy][Ee][Ss]) ;;
        *)
            echo "Kept your config.toml; nothing in it was changed. Edit it to change settings."
            echo "Start the app with ./start.sh"
            exit 0
            ;;
    esac
fi

# Checks one answer and prints it as a full path, or says on stderr what is wrong.
# The same code as the app's decides what counts as a build and a model.
CHECKS='
import json
import re
import sys
from pathlib import Path

from lbl.config import Config, load_config
from lbl.core.capability import detect_layout, discover_builds, first_gpu


def fail(message):
    sys.exit(message)


def folder(text):
    if not text.strip():
        fail("No folder given.")
    path = Path(text.strip()).expanduser().resolve()
    if not path.is_dir():
        fail(f"There is no folder {path}")
    return path


def check_llama(text):
    from lbl.services.builds import build_row

    path = folder(text)
    builds = discover_builds(path)
    if not builds:
        fail(f"No llama-server found in {path}. Give the folder of your built llama.cpp: "
             "your llama.cpp checkout, or the folder holding llama-server.")
    complete = [b for b in builds if (detect_layout(b)[1] / "llama-bench").is_file()]
    if not complete:
        fail(f"llama-server is in {path}, but llama-bench is not. The lab needs both: "
             "build all of llama.cpp.")
    if not any(first_gpu(build_row(b)["devices"]) for b in complete):
        print("Warning: this llama.cpp sees no graphics card. The app will start, but "
              "simple mode cannot measure without one.", file=sys.stderr)
    print(path)


def check_models(text):
    from lbl.services.models import scan_roots

    whole = text.strip()
    several = "," in whole and not Path(whole).expanduser().is_dir()
    paths = [folder(part) for part in (whole.split(",") if several else [whole])]
    found = scan_roots(paths)
    if not found:
        fail("No .gguf model files found in " + ", ".join(map(str, paths)))
    print(f"Found {len(found)} model(s).", file=sys.stderr)
    print(",".join(map(str, paths)))


def check_swap(text):
    from lbl.services.simple import llamaswap_models

    if not text.strip():
        return
    path = Path(text.strip()).expanduser().resolve()
    if not path.is_file():
        fail(f"There is no file {path}")
    if llamaswap_models(Config(llamaswap_config=path)) is None:
        fail(f"{path} cannot be read as a llama-swap config with models.")
    print(path)


def write(llama, models, swap):
    def put(text, start, line):
        return re.sub(f"(?m)^{start} = .*$", lambda _: line, text, count=1)

    def quoted(value):
        return json.dumps(value, ensure_ascii=False)

    text = Path("config.example.toml").read_text(encoding="utf-8")
    text = put(text, "engines_dir", f"engines_dir = {quoted(llama)}")
    several = "," in models and not Path(models).is_dir()
    roots = models.split(",") if several else [models]
    text = put(text, "model_roots", f"model_roots = {quoted(roots)}")
    if swap:
        text = put(text, "# llamaswap_config", f"llamaswap_config = {quoted(swap)}")
    Path("config.toml.new").write_text(text, encoding="utf-8")
    load_config("config.toml.new")
    Path("config.toml.new").replace("config.toml")


kind, *values = sys.argv[1:]
{"llama": check_llama, "models": check_models, "swap": check_swap, "write": write}[kind](*values)
'

check() {
    .venv/bin/python -I -c "$CHECKS" "$@"
}

# ask KIND QUESTION DEFAULT -> sets $answer to a checked value.
ask() {
    tries=0
    while :; do
        if [ -n "$3" ]; then
            printf '%s [%s]: ' "$2" "$3"
        else
            printf '%s (press Enter to skip): ' "$2"
        fi
        reply=
        read -r reply || [ -n "$reply" ] || fail "
No answer: the input ended. Nothing was saved. See ./install.sh --help."
        [ -n "$reply" ] || reply=$3
        if answer=$(check "$1" "$reply"); then
            return 0
        fi
        tries=$((tries + 1))
        [ "$tries" -lt 3 ] || fail "Stopping after three tries. Nothing was saved."
    done
}

asked=
if [ -n "$llama" ]; then
    llama=$(check llama "$llama") || exit 1
else
    default=$HOME/llama.cpp
    if [ ! -d "$default" ] && found=$(command -v llama-server); then
        default=$(dirname "$found")
    fi
    ask llama "Folder of your llama.cpp build" "$default"
    llama=$answer
    asked=1
fi

if [ -n "$models" ]; then
    models=$(check models "$models") || exit 1
else
    default=$HOME/models
    if [ ! -d "$default" ] && [ -d "$HOME/.cache/llama.cpp" ]; then
        default=$HOME/.cache/llama.cpp
    fi
    ask models "Folder with your model files (.gguf)" "$default"
    models=$answer
    asked=1
fi

if [ -n "$swap" ]; then
    swap=$(check swap "$swap") || exit 1
elif [ -n "$asked" ]; then
    default=
    [ ! -f "$HOME/.config/llama-swap/config.yaml" ] || default=$HOME/.config/llama-swap/config.yaml
    ask swap "Your llama-swap config file, if you use llama-swap" "$default"
    swap=$answer
fi

check write "$llama" "$models" "$swap" || fail "Could not write config.toml."
echo "Saved config.toml."
echo "Done. Start the app with ./start.sh"
