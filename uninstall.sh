#!/bin/sh
# Remove what installing and running llm-bench-lab put into this folder.
# Nothing outside this folder is ever deleted.
set -eu
cd -P "$(dirname "$0")"

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

yes_to() {
    printf '%s [y/N] ' "$1"
    reply=
    read -r reply || true
    case $reply in
        [Yy] | [Yy][Ee][Ss]) return 0 ;;
        *) return 1 ;;
    esac
}

# Deletes one entry of this folder. A link is removed itself, never followed.
remove() {
    if [ -L "$1" ]; then
        echo "$1 is a link to $(readlink "$1"): removing the link only."
        rm -f -- "./$1"
    else
        rm -rf --one-file-system -- "./$1"
    fi
}

grep -qx 'name = "llm-bench-lab"' pyproject.toml 2>/dev/null ||
    fail "This is not the llm-bench-lab folder. Nothing was removed."

if [ -f data/app.pid ]; then
    pid=$(cat data/app.pid)
    if [ -r "/proc/$pid/cmdline" ] && tr '\0' ' ' <"/proc/$pid/cmdline" | grep -q 'lbl\.main'; then
        fail "The app is still running (process $pid). Stop it with Ctrl+C first."
    fi
fi

results=data
if [ -x .venv/bin/python ] && [ -f config.toml ]; then
    results=$(.venv/bin/python -I -c 'from lbl.config import load_config; print(load_config().data_dir)' 2>/dev/null) || results=data
fi

echo "This removes the installed packages (.venv) and your settings (config.toml) from $(pwd)."
yes_to "Remove them?" || { echo "Nothing was removed."; exit 0; }

delete_results=
if [ -e data ] || [ -L data ]; then
    echo "The data folder holds your measurement results. Deleted results cannot be brought back."
    if yes_to "Also delete the results?"; then
        delete_results=1
    fi
fi

remove .venv
remove config.toml
for folder in src scripts tests; do
    [ ! -d "$folder" ] || find "$folder" -type d -name __pycache__ -prune -exec rm -rf -- {} +
done
[ -z "$delete_results" ] || remove data

echo "Removed."
if [ "$results" != data ]; then
    echo "Your results are in $results (data_dir in config.toml). That folder was not touched."
elif [ -e data ]; then
    echo "Your results are still in the data folder."
fi
echo "To remove the app itself, delete the folder $(pwd)."
