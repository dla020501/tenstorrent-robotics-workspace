#!/usr/bin/env bash
# Headless CPU simulation of the saved pi0 and Octo actions.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
venv=${LIBERO_VENV:-"$root/.venv-libero"}
"${PYTHON:-python3.10}" -m venv "$venv"
python="$venv/bin/python"
"$python" -m pip install 'pip>=24' 'setuptools<81' wheel
"$python" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.2.2+cpu'
"$python" -m pip install numpy==1.22.4
"$python" -m pip install robosuite==1.4.0 mujoco==2.3.7 bddl==1.0.1 numba==0.56.4 scipy==1.10.1 numpy==1.22.4 \
    opencv-python==4.6.0.66 PyOpenGL==3.1.7 matplotlib==3.5.3 gym==0.25.2 PyYAML==6.0.1 easydict==1.9 future==0.18.2 termcolor==2.4.0
source_dir="$venv/src/LIBERO"
rev=8f1084e3132a39270c3a13ebe37270a43ece2a01
if [[ ! -d "$source_dir/.git" ]]; then
    git init -q "$source_dir"
    git -C "$source_dir" remote add origin https://github.com/Lifelong-Robot-Learning/LIBERO.git
fi
if ! git -C "$source_dir" rev-parse --verify -q HEAD >/dev/null; then
    git -C "$source_dir" fetch --depth 1 origin "$rev"
    git -C "$source_dir" checkout -q --detach FETCH_HEAD
fi
test "$(git -C "$source_dir" rev-parse HEAD)" = "$rev"
touch "$venv/.robotics-setup-complete"
printf 'LIBERO Python: %s\n' "$python"
