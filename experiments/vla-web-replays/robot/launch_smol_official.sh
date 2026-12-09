set -eu
r=/data/s2/minseok/vla-web-replays/robot
source /data/s2/minseok/vla7/base_env.sh
export TT_VISIBLE_DEVICES=17 TT_METAL_VISIBLE_DEVICES=17
export PYTHONPATH="$r:/data/s2/minseok/vla7/nativepy:/data/s2/minseok/vla7/src/tt-metal:/data/s2/minseok/vla7/smolvision:$PYTHONPATH"
cd "$r"
for arm in tt cpu; do
 timeout 1300 /workspace/workspace/.venv/bin/python -u smol_official_capture.py "$arm" >"logs/smol-official-$arm.run" 2>&1
done
