set -eu
r=/data/s2/minseok/vla-web-replays/robot
source /data/s2/minseok/vla7/base_env.sh
export TT_VISIBLE_DEVICES="$2" TT_METAL_VISIBLE_DEVICES="$2"
if [ "$1" = smol ]; then
 source /workspace/workspace/outputs/tt_research_readiness/bundle.sh
 export PYTHONPATH="$r:/data/s2/minseok/vla7/smolvision:/workspace/workspace:$PYTHONPATH"
else
 export PYTHONPATH="$r:$PYTHONPATH"
fi
cd "$r"
timeout 1800 /workspace/workspace/.venv/bin/python -u "$1"_capture.py > "logs/$1.run" 2>&1
