#!/usr/bin/env bash
# Only NumPy is needed for the archived PhysX scoring equations.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
venv=${SCORES_VENV:-"$root/.venv-scores"}
"${PYTHON:-python3.12}" -m venv "$venv"
"$venv/bin/python" -m pip install 'numpy==1.26.4'
touch "$venv/.robotics-setup-complete"
