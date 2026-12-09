study=/data/s2/minseok/vla7
export PYTHONPATH="$study/isaac/isaacgym/python:$study/src/HumanVLA"
export LD_LIBRARY_PATH="$(dirname "$(find "$study/isaac/interpreters" -name libpython3.8.so.1.0 -print -quit)"):$study/isaac/isaacgym/python/isaacgym/_bindings/linux-x86_64"
export TORCH_EXTENSIONS_DIR="$study/isaac/torch-ext" MAX_JOBS=3
ulimit -c 0
