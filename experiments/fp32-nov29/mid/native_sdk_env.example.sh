# Set MAPUSH_ISAAC_ENV to this file, MAPUSH_ISAAC_GYM to the licensed Isaac Gym
# distribution's python directory and MAPUSH_ISAAC_BIN to a compatible Python 3.8.
export PYTHONPATH="$MAPUSH_ISAAC_GYM${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$MAPUSH_ISAAC_GYM/isaacgym/_bindings/linux-x86_64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$TMPDIR/mapush-gymtorch}"
export MAX_JOBS=3
ulimit -c 0
