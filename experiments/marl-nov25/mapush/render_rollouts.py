"""Encode terminal-inclusive physics trajectory frames. Each worker owns one CPU/EGL renderer."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import json
import os
import subprocess
import numpy as np
import torch
from mapush_sim import MapushEnv

def render_jobs(files):
    torch.set_num_threads(1)
    root=Path(__file__).resolve().parent
    env=MapushEnv()
    for src in files:
        info=json.loads(src.read_text())
        dst=root/info['video']
        if dst.exists():continue
        trajectory=np.load(root/info["trajectory"])
        env.reset(info["seed"])
        assert env.init_hash()==info["initial_sha256"]
        qpos=trajectory["qpos"]
        temp=dst.with_suffix(".partial.mp4")
        ff=subprocess.Popen(["ffmpeg","-nostdin","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
                             "-s","512x360","-framerate","10","-i","pipe:0","-an","-c:v","libx264","-crf","25",
                             "-threads","1","-pix_fmt","yuv420p","-movflags","+faststart",str(temp)],stdin=subprocess.PIPE)
        for idx in sorted(set([*range(0,len(qpos),5),len(qpos)-1])):
            env.data.qpos[:]=qpos[idx]
            ff.stdin.write(env.render().tobytes())
        ff.stdin.close()
        if ff.wait():raise RuntimeError(f"Encoding failed: {dst}")
        os.replace(temp,dst)
        print(dst.name,flush=True)
    env.close()

if __name__=="__main__":
    root=Path(__file__).resolve().parent
    pending=sorted([*(root/'trajectories').glob('*.json'),*(root/'extra').glob('*.json')])
    assert len(pending)==64
    with ProcessPoolExecutor(max_workers=6,mp_context=get_context("spawn")) as pool:
        list(pool.map(render_jobs,[pending[i::6] for i in range(6)]))
