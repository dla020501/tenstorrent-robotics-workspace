set -eu
r=/data/s2/minseok/vla-web-replays/robot
source /data/s2/minseok/vla7/base_env.sh
source /workspace/workspace/outputs/tt_research_readiness/bundle.sh
export TT_VISIBLE_DEVICES=15 TT_METAL_VISIBLE_DEVICES=15
export PYTHONPATH="$r:/data/s2/minseok/vla7/smolvision:/workspace/workspace:$PYTHONPATH"
cd "$r"
timeout 2000 /workspace/workspace/.venv/bin/python -u smol_tail_capture.py >logs/smol-tail.run 2>&1
