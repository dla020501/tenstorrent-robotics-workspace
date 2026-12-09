#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
source /data/s2/minseok/vla7/base_env.sh
export PYTHONPATH="$here:/data/s2/minseok/vla7/aloha_deps:$PYTHONPATH"
exec /workspace/workspace/.venv/bin/python "$here/act_full_env.py" "$@"
