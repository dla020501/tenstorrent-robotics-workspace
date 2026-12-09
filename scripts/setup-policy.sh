#!/usr/bin/env bash
# Install the CPU policy and simulator. The optional TT worker uses its own runtime.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
venv=${POLICY_VENV:-"$root/.venv-policy"}
"${PYTHON:-python3.12}" -m venv "$venv"
python="$venv/bin/python"
"$python" -m pip install 'pip>=24'
"$python" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu' 'torchvision==0.26.0+cpu'
"$python" -m pip install -r "$root/scripts/policy-requirements.txt"
# The historical run used only LeRobot's policy source, with the CPU torch wheels above.
"$python" -m pip install --no-deps 'https://codeload.github.com/huggingface/lerobot/tar.gz/b883328e6c95681ca90a18b102e4ae5e1f91e2bf'
"$python" -c 'import cv2, gym_pusht, gym_aloha; from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy'
touch "$venv/.robotics-setup-complete"
printf 'Policy Python: %s\n' "$python"
