set -eu
out=$(cd "$(dirname "$0")/jepa-cpu" && pwd)
bench=/workspace/vla-jepa-base-p150/demo/harness
(source /workspace/workspace/outputs/tt_research_readiness/bundle.sh; export HF_HUB_OFFLINE=1; exec timeout 650 /workspace/workspace/.venv/bin/python -u "$out/cpu_policy.py") >"$out/server.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
for i in $(seq 1 120); do [ -S "$out/policy.sock" ] && break; kill -0 "$pid"; sleep 1; done
export LIBERO_CONFIG_PATH=/data/s2/minseok/vla-jepa/rollout-sim-config PYTHONPATH=/workspace/workspace/third_party/LIBERO MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
timeout 450 /data/s2/minseok/vla-jepa/rollout-sim-venv/bin/python -u "$bench/libero_client.py" --socket "$out/policy.sock" --out "$out/results" --suites libero_goal --tasks 1 --episodes 1 --workers 1 --video-mode all --full-render --video-every-step >"$out/client.log" 2>&1
