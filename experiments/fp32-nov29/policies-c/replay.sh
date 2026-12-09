#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p logs videos records weights native
./launch_one.sh human 24 human.py
./launch_one.sh dexvla 26 dex.py dexvla
./launch_one.sh divla 27 dex.py divla
./launch_one.sh edge-train 28 edge_train.py
./launch_one.sh flow 29 flow.py
./launch_one.sh flow-roll 29 flow_roll.py
./edge_queue.sh
./launch_one.sh dex-transfer 26 dex_transfer.py dexvla
./launch_one.sh di-transfer 27 dex_transfer.py divla
python fetch_human_motion.py
./human_motion_env.sh
./launch_one.sh human-real-motion 29 human_motion.py
MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 /workspace/workspace/.venv/bin/python human_motion_video.py
./human_camera_probe.sh
python blocker_probe.py
python provenance.py
python assemble.py
