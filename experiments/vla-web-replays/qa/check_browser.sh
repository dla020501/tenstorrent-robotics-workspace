#!/bin/bash
set -eu
qa=/data/s2/minseok/vla-web-replays/qa
python3 -m http.server 8736 --bind 127.0.0.1 --directory /workspace/workspace/outputs/vla-web/dist > "$qa/http.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
for i in {1..40}; do curl -fsS http://127.0.0.1:8736/ -o /dev/null 2>/dev/null && break; sleep .15; done
PLAYWRIGHT_BROWSERS_PATH="$qa/browsers" "$qa/venv/bin/python" "$qa/browser.py" "$@"
