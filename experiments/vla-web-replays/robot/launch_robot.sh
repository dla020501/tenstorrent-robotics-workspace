set -eu
r=/data/s2/minseok/vla-web-replays/robot
source /data/s2/minseok/vla7/base_env.sh
export TT_VISIBLE_DEVICES="$2" TT_METAL_VISIBLE_DEVICES="$2"
export PYTHONPATH="$r:/data/s2/minseok/vla7/aloha_deps:$PYTHONPATH"
cd "$r"
timeout 3600 /workspace/workspace/.venv/bin/python -u "$1"_capture.py "$1" "${3:-all}" > "logs/$1-${3:-all}.run" 2>&1
