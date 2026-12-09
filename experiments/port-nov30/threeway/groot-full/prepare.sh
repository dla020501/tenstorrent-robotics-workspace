#!/usr/bin/env bash
# Expects a working TT PJRT PyTorch runtime, uv, git and enough disk for the NVIDIA weights.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
if [[ ! -d author ]]; then
  git clone --depth 1 --branch n1.5-release https://github.com/NVIDIA/Isaac-GR00T.git author
  test "$(git -C author rev-parse HEAD)" = 4af2b622892f7dcb5aae5a3fb70bcb02dc217b96
fi
if [[ ! -d pytorch3d-src ]]; then
  git clone --depth 1 --branch v0.7.6 https://github.com/facebookresearch/pytorch3d.git pytorch3d-src
  test "$(git -C pytorch3d-src rev-parse HEAD)" = f34104cf6ebefacd7b7e07955ee7aaa823e616ac
fi
uv pip install --python /opt/venvs/forge/bin/python --target deps --no-deps -r deps.txt
