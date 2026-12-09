# Source inside a subshell to use the cached VLA-JEPA Metalium build.
rt=/data/s2/minseok/vla-jepa/bundle-runtime/opt
export TT_METAL_HOME="$rt/tt-metal" TT_METAL_RUNTIME_ROOT="$rt/tt-metal"
export TT_METAL_CACHE=/data/s2/minseok/vla-jepa/metal-cache
export LD_LIBRARY_PATH="$rt/tt-metal/build/lib:$rt/openmpi-v5.0.7-ulfm/lib"
export PYTHONPATH="$rt/tt-metal/ttnn:$rt/tt-metal:$rt/tt-venv/lib/python3.12/site-packages"
export PYTHONDONTWRITEBYTECODE=1
