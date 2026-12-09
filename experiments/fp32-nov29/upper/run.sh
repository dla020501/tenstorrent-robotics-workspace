#!/bin/bash
set -eu
cd "$(dirname "$0")"
source "${TT_BUNDLE_ENV:-/workspace/workspace/outputs/tt_research_readiness/bundle.sh}"
export PYTHONPATH="$PWD/deps:$PWD/../mapush:$PYTHONPATH"
export TT_VISIBLE_DEVICES="${MAPUSH_CHIP:-13}" TT_METAL_VISIBLE_DEVICES="${MAPUSH_CHIP:-13}"
export MAPUSH_NATIVE_ENV="${MAPUSH_NATIVE_ENV:-/data/s2/minseok/marl-nov25/mapush/native_runtime.sh}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1
mkdir -p "$PWD/cache/tmp"
export TMPDIR="$PWD/cache/tmp" OMPI_MCA_orte_tmpdir_base="$PWD/cache/tmp" PRTE_MCA_prte_tmpdir_base="$PWD/cache/tmp" PMIX_MCA_pmix_server_tmpdir="$PWD/cache/tmp"
ulimit -c 0
exec "${MAPUSH_PYTHON:-/workspace/workspace/.venv/bin/python}" -u "$@"
