cd /data/s2/minseok/vla7
source /workspace/workspace/outputs/tt_research_readiness/bundle.sh
export PYTHONPATH="/data/s2/minseok/vla7/src/lerobot033/src:/data/s2/minseok/vla7/robotpy:/data/s2/minseok/vla7/py:/workspace/workspace:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 SDL_VIDEODRIVER=dummy MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
