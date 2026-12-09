#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$TASK_ROOT"
/opt/venvs/metal/bin/python -m venv .venv-tt
.venv-tt/bin/python -m pip install -r requirements-tenstorrent.txt
printf '%s\n' '/opt/venvs/metal/lib/python3.12/site-packages' > .venv-tt/lib/python3.12/site-packages/tenstorrent_runtime.pth
.venv-tt/bin/python -m decplm_mujoco.convert_assets
.venv-tt/bin/python decplm_mujoco/assets/validate_conversion.py
