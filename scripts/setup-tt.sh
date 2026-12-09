#!/usr/bin/env bash
# User-space software for the Blackhole port worker. Requires a functioning Tenstorrent KMD.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
venv=${TT_VENV:-"$root/.venv-tt"}
"${PYTHON:-python3.12}" -m venv "$venv"
"$venv/bin/python" -m pip install 'pip>=24'
"$venv/bin/python" -m pip install 'https://pypi.eng.aws.tenstorrent.com/pjrt-plugin-tt/pjrt_plugin_tt-1.4.0-cp312-cp312-manylinux_2_34_x86_64.whl'
"$venv/bin/python" -c 'import torch_xla; from importlib.metadata import version; print("PJRT", version("pjrt-plugin-tt"), "torch-xla", version("torch-xla"))'
touch "$venv/.robotics-setup-complete"
printf 'TT_WORKER_PYTHON=%s/bin/python\n' "$(cd "$venv" && pwd -P)"
