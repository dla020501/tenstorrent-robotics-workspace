#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p cache/tmp cache/metal
export TT_VISIBLE_DEVICES=9 TT_METAL_VISIBLE_DEVICES=9 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD/cache/tmp" TT_METAL_CACHE="$PWD/cache/metal" PYTHONDONTWRITEBYTECODE=1
export OMPI_MCA_orte_tmpdir_base="$TMPDIR" PRTE_MCA_prte_tmpdir_base="$TMPDIR" PMIX_MCA_pmix_server_tmpdir="$TMPDIR"
unset PYTHONPATH
ulimit -c 0
exec /opt/venvs/forge/bin/python -u "$@"
