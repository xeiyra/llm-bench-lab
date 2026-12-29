#!/bin/sh
# Start llm-bench-lab and open it in the browser. Stop it with Ctrl+C.
set -eu
cd "$(dirname "$0")"

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

command -v uv >/dev/null 2>&1 || fail "uv is not installed. See README.md."
py=.venv/bin/python
[ -x "$py" ] || fail "Not installed yet. Run ./install.sh first."
where=$("$py" -I -c '
import sys

from lbl.config import load_config

try:
    config = load_config()
except Exception as exc:
    sys.exit(f"config.toml cannot be read: {exc}")
print(config.bind_host, config.bind_port)
') || exit 1
host=${where% *}
port=${where#* }
if [ "$host" = 0.0.0.0 ]; then
    url=http://127.0.0.1:$port
else
    url=http://$host:$port
fi

# 0: this app answers there. 1: nothing does. 2: another program does.
look() {
    "$py" -I -c '
import sys
import urllib.error
import urllib.request

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
try:
    body = opener.open(sys.argv[1], timeout=5).read()
except urllib.error.HTTPError:
    sys.exit(2)
except OSError:
    sys.exit(1)
except Exception:
    sys.exit(2)
sys.exit(0 if b"llm-bench-lab" in body else 2)
' "$url"
}

open_page() {
    if [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
        "$py" -I -m webbrowser "$url" >/dev/null 2>&1 || true
    fi
}

if look; then state=0; else state=$?; fi
case $state in
    0) echo "Already running: $url"; open_page; exit 0 ;;
    2) fail "Another program uses port $port. Set bind_port in config.toml to another number." ;;
esac

# Open the page once the app answers. $$ becomes the app itself (exec below),
# so this stops waiting when the app is gone.
(
    while kill -0 $$ 2>/dev/null; do
        if look; then
            open_page
            break
        fi
        sleep 1
    done
) &

echo "Starting. The page is $url (the first start takes a little longer). Stop with Ctrl+C."
exec uv run --no-dev --frozen uvicorn lbl.main:app --host "$host" --port "$port"
