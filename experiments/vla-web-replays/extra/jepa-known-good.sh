#!/bin/bash
set -eu
ulimit -c 0
out=$(cd "$(dirname "$0")" && pwd)
run="$out/jepa-known-good"; mkdir -p "$run"
socket="$run/policy.sock"
rt=/data/s2/minseok/vla-jepa/bundle-runtime/opt
bench=/workspace/vla-jepa-base-p150/demo/harness
TT_VISIBLE_DEVICES=17 TT_METAL_VISIBLE_DEVICES=17 TT_DEVICE_ID=0 VLA_JEPA_DISPATCH=eth \
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_HOME="$rt/tt-metal" TT_METAL_RUNTIME_ROOT="$rt/tt-metal" \
  TT_METAL_CACHE=/data/s2/minseok/vla-jepa/metal-cache LD_LIBRARY_PATH="$rt/tt-metal/build/lib:$rt/openmpi-v5.0.7-ulfm/lib" \
  PYTHONPATH="/workspace/vla-jepa-rollout/npu/megakernel/galaxy-code:$rt/tt-metal/ttnn:$rt/tt-metal:$rt/tt-venv/lib/python3.12/site-packages" \
  timeout 2600 /opt/venvs/metal/bin/python -u "$bench/policy_server.py" --weights-dir /data/s2/minseok/vla-jepa/VLA-JEPA-LIBERO-735d9f69 --socket "$socket" --info-out "$run/device.json" --torch-threads 4 > "$run/server.log" 2>&1 &
server=$!
for i in {1..1200}; do
  if [ -f "$run/device.json" ]; then break; fi
  kill -0 "$server" || exit 1
  sleep 1
done
[ -f "$run/device.json" ] || exit 1
LIBERO_CONFIG_PATH=/data/s2/minseok/vla-jepa/rollout-sim-config PYTHONPATH=/workspace/workspace/third_party/LIBERO \
 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 \
 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
 timeout 1400 /data/s2/minseok/vla-jepa/rollout-sim-venv/bin/python -u "$bench/libero_client.py" --socket "$socket" --out "$run/results" --suites libero_spatial,libero_object,libero_goal,libero_10 --tasks 1 --episodes 1 --workers 1 --video-mode all --full-render --video-every-step > "$run/client.log" 2>&1
kill -TERM "$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["pid"])' "$run/device.json")"
wait "$server"
