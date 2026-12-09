import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from gpu_rollout import Policy, image_hash, metrics, split_image
from simulation import ROOT, advance, start_scene
from scene import render
import mujoco as mj

repo = Path('/workspace/workspace/ttest/rdt2-tenstorrent')
out = repo / "results/rollout-gpu-a6000"
base = ROOT / "baseline"
actions = np.load(out / "actions.npz")
refs = np.load(base / "actions.npz")
noise = np.load(base / "noise.npy")

def video():
    with (out/'trajectory.csv').open() as f:
        gpu_steps = list(csv.DictReader(f))
    with (base/'trajectory.csv').open() as f:
        base_steps = list(csv.DictReader(f))
    model, cpu = start_scene()
    _, npu = start_scene()
    _, gpu = start_scene()
    delta = dict(cpu=0., npu=0., gpu=0.)
    encode = ['ffmpeg','-y','-hide_banner','-loglevel','error','-f','rawvideo','-pixel_format','rgb24','-video_size','672x248','-framerate','10','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'rollout-comparison.mp4')]
    with mj.Renderer(model,224,224) as renderer, subprocess.Popen(encode,stdin=subprocess.PIPE) as proc:
        for i in range(25):
            views = {}
            for name, d, arr in [('cpu',cpu,refs['cpu']),('npu',npu,refs['npu']),('gpu',gpu,actions['gpu_closed_loop'])]:
                frames = []
                def capture(t, state):
                    if t%3==2:
                        frames.append(render(renderer,state,'angle'))
                rows = advance(model,d,arr[i],i,on_step=capture)
                views[name] = frames
                recorded = gpu_steps if name=='gpu' else base_steps
                for row in rows:
                    ref = recorded[row['step']]
                    assert row['gpu_reward'] == int(ref[name+'_reward'])
                    for body in ('cube','left','right'):
                        for a in 'xyz':
                            k = body+'_'+a
                            delta[name]=max(delta[name],abs(row['gpu_'+k]-float(ref[name+'_'+k])))
            for j in range(8):
                canvas=Image.new('RGB',(672,248))
                for column,name in enumerate(('cpu','npu','gpu')):
                    canvas.paste(views[name][j], (column*224,24))
                    ImageDraw.Draw(canvas).text((column*224+4,5),f"{name.upper()}    {(i*24+j*3+3)/30:4.1f}s",fill='white')
                proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0
    print('replay max position differences (m):',delta,flush=True)
    assert max(delta.values()) < 1e-6
    return delta

def shadow():
    torch.set_num_threads(12)
    p = Policy(repo / 'checkpoints', torch.device('cpu'))
    a = np.stack([p.action(split_image(out / 'wrist' / f'{i:02d}.png'), noise[i]) for i in range(25)])
    np.save(out/'cpu_on_gpu_images.npy',a)
    m = metrics(actions['gpu_closed_loop'],a)
    print('cpu reference on GPU observations:',m,flush=True)
    return m

if __name__=='__main__':
    mode=argparse.ArgumentParser()
    mode.add_argument('mode',choices=['video','shadow'])
    name=mode.parse_args().mode
    result=video() if name=='video' else shadow()
    (out/f'{name}-validation.json').write_text(json.dumps(result,indent=2)+'\n')
