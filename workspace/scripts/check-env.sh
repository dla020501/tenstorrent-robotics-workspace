#!/usr/bin/env bash
set -euo pipefail
test "$(id -un)" = minseok
source /etc/tt-env.sh
printf 'User: %s; device nodes: ' "$(id -un)"
find /dev/tenstorrent -maxdepth 1 -type c | wc -l
findmnt /dev/hugepages-1G
clang-20 --version | head -n 1
clang-17 --version | head -n 1
cmake --version | head -n 1
test -x /opt/ttmlir-toolchain/bin/mlir-opt
for env in tools metal forge onnx transformers blacksmith exalens; do
    echo "Checking $env"
    uv pip check --python "/opt/venvs/$env/bin/python"
done
tt-env metal
python -c 'import ttnn, torch; print("TT-NN:", ttnn.__file__, "Torch:", torch.__version__)'
tt-env forge
python -c 'import jax, torch, tt_torch, pjrt_plugin_tt; print("Forge/XLA imports OK; JAX:", jax.__version__)'
tt-env onnx
python -c 'import forge, onnx, tvm; print("Forge-ONNX imports OK")'
tt-env tools
tt-smi --version
tt-env transformers
python -c 'import tt_transformers, ttnn; print("TT Transformers:", tt_transformers.__version__)'
tt-env blacksmith
python -c 'import blacksmith, jax, flax; print("Blacksmith:", blacksmith.__file__, "JAX:", jax.__version__)'
tt-env exalens
python -c 'import ttexalens; from ttexalens._native_ttexalens import ElfFile; print("Exalens native import OK")'
tt-exalens --help > /dev/null
tt-env vllm
python /usr/local/lib/tt-minseok/check-vllm-dependencies.py
python -c 'import vllm, vllm_tt_plugin; print("vLLM:", vllm.__version__); print("TT plugin:", vllm_tt_plugin.__file__)'
tt-env tools
tt-toplike --version
rustc --version
riscv-tt-elf-g++ --version | head -n 1
tmux -V
nano --version | head -n 1
