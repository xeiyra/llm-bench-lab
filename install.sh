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

[ "$(uname -s)" = Linux ] || fail "This script is for Linux. On Windows, use install.ps1 (see README.md)."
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

# Checks one answer and prints it as a full path, or says on stderr what is wrong
# (src/lbl/install_checks.py, shared with install.ps1).
check() {
    .venv/bin/python -I -m lbl.install_checks "$@"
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
