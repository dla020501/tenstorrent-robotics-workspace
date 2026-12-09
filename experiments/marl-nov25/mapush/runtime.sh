source /workspace/workspace/outputs/tt_research_readiness/bundle.sh
export TT_VISIBLE_DEVICES=17 TT_METAL_VISIBLE_DEVICES=17
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1
ulimit -c 0
