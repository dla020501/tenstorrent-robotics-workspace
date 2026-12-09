#!/bin/bash
set -eu
ulimit -c 0
rt=/data/s2/minseok/vla-jepa/bundle-runtime/opt
out=/workspace/vla-jepa-rollout/npu/megakernel
TT_VISIBLE_DEVICES=1 TT_METAL_VISIBLE_DEVICES=1 TT_DEVICE_ID=0 VLA_JEPA_DISPATCH=eth \
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 \
TT_METAL_HOME="$rt/tt-metal" TT_METAL_RUNTIME_ROOT="$rt/tt-metal" \
TT_METAL_CACHE=/data/s2/minseok/vla-jepa/metal-cache \
LD_LIBRARY_PATH="$rt/tt-metal/build/lib:$rt/openmpi-v5.0.7-ulfm/lib" \
PYTHONPATH="/workspace/vla-jepa-rollout/npu/megakernel/galaxy-code:$rt/tt-metal/ttnn:$rt/tt-metal:$rt/tt-venv/lib/python3.12/site-packages" \
exec /opt/venvs/metal/bin/python -u /workspace/vla-jepa-base-p150/demo/harness/policy_server.py \
  --weights-dir /data/s2/minseok/vla-jepa/VLA-JEPA-LIBERO-735d9f69 --socket "$out/policy.sock" \
  --info-out "$out/device.json" --torch-threads 8 --log-every 10
