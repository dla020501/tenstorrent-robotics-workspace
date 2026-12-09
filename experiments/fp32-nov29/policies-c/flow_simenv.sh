cd /data/s2/minseok/vla7
simbase="$PWD/src/FlowPolicy/third_party"
export PYTHONPATH="$PWD/sim310:$simbase/mujoco-py-2.1.2.14:$simbase/rrl-dependencies/mjrl:$simbase/rrl-dependencies/mj_envs:$simbase/Metaworld:$PWD/src/FlowPolicy/FlowPolicy"
export MUJOCO_PY_MUJOCO_PATH="$PWD/simsdk/mujoco210" MUJOCO_PY_FORCE_CPU=1
export LD_LIBRARY_PATH="$PWD/simsdk/usr/lib/x86_64-linux-gnu:$MUJOCO_PY_MUJOCO_PATH/bin"
export CPATH="$PWD/simsdk/usr/include" LIBRARY_PATH="$PWD/simsdk/usr/lib/x86_64-linux-gnu:$MUJOCO_PY_MUJOCO_PATH/bin" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
