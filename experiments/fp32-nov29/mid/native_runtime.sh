here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${MAPUSH_ISAAC_ENV:-/data/s2/minseok/vla7/human_isaac_env.sh}"
export PYTHONPATH="$here/native/upstream:$here/native/deps:$PYTHONPATH"
export LD_LIBRARY_PATH="$here/native/lib/stubs:$LD_LIBRARY_PATH"
export PATH="${MAPUSH_ISAAC_BIN:-/data/s2/minseok/vla7/isaac/venv/bin}:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
cd "$here/native/upstream"
