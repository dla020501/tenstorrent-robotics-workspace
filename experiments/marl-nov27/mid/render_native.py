"""Render the exact saved Isaac/PhysX actor and joint poses with the author-provided Go1 visual MJCF."""
import json
import time
import subprocess
import os
from pathlib import Path
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
import torch
import numpy as np
from mapush_sim import MapushEnv

def render_rows(root,vis,names,assigned):
    for row in assigned:
        dst=root/row['video']
        if dst.exists():continue
        tr=np.load(root/row['trajectory'])
        ids=[tr['joint_names'].tolist().index(n) for n in names]
        roots=tr['root']
        dofs=tr['dof'].reshape(-1,2,12,2)
        origin=tr['origin']
        temp=dst.with_suffix('.partial.mp4')
        ff=subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','512x360',
                            '-framerate','10','-i','pipe:0','-an','-c:v','libx264','-threads','1','-crf','25','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)],stdin=subprocess.PIPE)
        for idx in sorted(set([*range(0,len(roots),5),len(roots)-1])):
            states=roots[idx]
            for actor,adr in enumerate(vis.root_q):
                vis.data.qpos[adr:adr+3]=states[actor,:3]-origin
                vis.data.qpos[adr+3:adr+7]=np.roll(states[actor,3:7],1)
            vis.data.qpos[vis.q]=dofs[idx,:,:,0][:,ids]
            vis.goal=(states[3,:2]-origin[:2]).copy()
            ff.stdin.write(vis.render().tobytes())
        ff.stdin.close()
        if ff.wait():raise RuntimeError(dst)
        os.replace(temp,dst)
        print(dst.name,flush=True)

def jobs(shard):
    root=Path(__file__).resolve().parent
    torch.set_num_threads(1)
    vis=MapushEnv()
    vis.reset(0)
    names=[f"{leg}_{joint}_joint" for leg in ("FL","FR","RL","RR") for joint in ("hip","thigh","calf")]
    while True:
        entries=[]
        for document in sorted((root/'native_runs').glob('*.json')):
            entries+=json.loads(document.read_text())
        assigned=[r for r in entries if (r['seed']*4+r['env_index'])%6==shard]
        render_rows(root,vis,names,assigned)
        if len(entries)==112:break
        time.sleep(2)
    vis.close()

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6,mp_context=get_context('spawn')) as pool:
        list(pool.map(jobs,range(6)))
