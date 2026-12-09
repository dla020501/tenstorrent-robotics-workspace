#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
case "$1" in
  resident_ppo.py) device="$2";;
  evaluate.py|author_updated.py) device="$3";;
  *) device="${2:-cpu}";;
esac
if [[ "$device" == xla ]]; then
  mkdir -p /tmp/ttrl-locks
  exec flock -n "/tmp/ttrl-locks/chip${MAPUSH_CHIP}.lock" timeout 1500 "$MAPUSH_FORGE_PYTHON" -u "$@"
fi
exec timeout 1500 "$MAPUSH_FORGE_PYTHON" -u "$@"
