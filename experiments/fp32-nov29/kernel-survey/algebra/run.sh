#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p rows ir logs cache tmp
exec 9>/tmp/ttrl-locks/chip19.lock
flock -n 9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 TT_VISIBLE_DEVICES=19 TT_METAL_VISIBLE_DEVICES=19 TMPDIR="$PWD/tmp" TT_METAL_CACHE="$PWD/cache"
unset PYTHONPATH LD_LIBRARY_PATH TT_METAL_HOME TT_METAL_RUNTIME_ROOT
ulimit -c 0
if [ "$#" -eq 0 ]; then
    set -- sum variance logsumexp cdf_boundaries inverse_cdf inverse_cdf_unrolled multinomial categorical normal_logprob mvn_logprob mvn_from_cov_logprob cholesky cholesky_ex cholesky_unrolled solve solve_ex triangular triangular_unrolled qr slogdet eigvalsh svdvals
fi
for op in "$@"; do
    rc=0
    timeout 90 /opt/venvs/forge/bin/python -u probe.py "$op" >"logs/$op.log" 2>&1 || rc=$?
    echo "$op $rc" >> logs/exits.txt
    if [ "$rc" -eq 124 ]; then exit 124; fi
done
