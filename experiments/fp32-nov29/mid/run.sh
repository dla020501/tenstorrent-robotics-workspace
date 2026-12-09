#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
if [[ "$1" == fixed_inputs.py || ( "$1" == evaluate.py || "$1" == author_updated.py ) && "$2" == xla ]]; then
  until [[ -f strict-ready.json ]]; do sleep 1; done
fi
case "$1" in
  resident_ppo.py) device="$2";;
  evaluate.py|author_updated.py) device="$3";;
  *) device="${2:-cpu}";;
esac
if [[ "$device" == xla ]]; then
  mkdir -p /tmp/ttrl-locks
  exec flock -w 1200 "/tmp/ttrl-locks/chip${MAPUSH_CHIP}.lock" timeout 1500 "$MAPUSH_FORGE_PYTHON" -u "$@"
fi
exec timeout 1500 "$MAPUSH_FORGE_PYTHON" -u "$@"
