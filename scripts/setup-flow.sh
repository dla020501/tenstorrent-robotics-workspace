#!/usr/bin/env bash
# Install the original FlowPolicy Adroit environment for saved-action replay on Linux x86_64.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
venv=${FLOW_VENV:-"$root/.venv-flow"}
"${PYTHON:-python3.10}" -m venv "$venv"
py="$venv/bin/python"
"$py" -m pip install 'setuptools<70' wheel
"$py" -m pip install numpy==1.26.4 Cython==0.29.37 gym==0.23.1 scipy==1.10.1 fasteners==0.20 glfw==2.11.0 cffi==2.1.1 imageio==2.34.0 six
repo="$venv/src/FlowPolicy"
rev=86d10c14972b4eab083abec9026749c340f8e5ed
if [[ ! -d "$repo/.git" ]]; then
    git init -q "$repo"
    git -C "$repo" remote add origin https://github.com/zql-kk/FlowPolicy.git
fi
if ! git -C "$repo" rev-parse --verify -q HEAD >/dev/null; then
    git -C "$repo" fetch --depth 1 origin "$rev"
    git -C "$repo" checkout -q --detach FETCH_HEAD
fi
test "$(git -C "$repo" rev-parse HEAD)" = "$rev"
sdk="$venv/src/mujoco210"
if [[ ! -f "$sdk/bin/libmujoco210.so" ]]; then
    archive="$venv/src/mujoco210-linux-x86_64.tar.gz"
    curl -fL --retry 3 -o "$archive" https://github.com/google-deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz
    printf '%s  %s\n' a436ca2f4144c38b837205635bbd60ffe1162d5b44c87df22232795978d7d012 "$archive" | sha256sum -c -
    tar xzf "$archive" -C "$venv/src"
fi
touch "$venv/.robotics-setup-complete"
printf 'Flow Python: %s\n' "$py"
