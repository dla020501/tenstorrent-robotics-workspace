"""Render two time-synchronized views of actual recorded Isaac actor transforms; no new dynamics rollout."""
import os
import json
import time
import hashlib
import subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import torch
import mujoco
from PIL import Image,ImageDraw,ImageFont
from mapush_sim import MapushEnv

ROOT=Path(__file__).resolve().parent

def encode(path,metadata):
    tr=np.load(path)
    roots,dof=tr['root'],tr['dof'].reshape(-1,2,12,2)
    origin=tr['origin']
    torch.set_num_threads(1)
    env=MapushEnv();env.reset(0)
    renderer=mujoco.Renderer(env.model, height=288,width=448)
    order=[f'{leg}_{joint}_joint' for leg in ('FL','FR','RL','RR') for joint in ('hip','thigh','calf')]
    ids=[tr['joint_names'].tolist().index(n) for n in order]
    ffdir=ROOT/'media';ffdir.mkdir(exist_ok=True)
    out=ffdir/(path.stem+'.mp4')
    temp=out.with_suffix('.partial.mp4')
    proc=subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','896x326','-framerate','10',
        '-i','pipe:0','-an','-c:v','libx264','-threads','1','-preset','fast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)],stdin=subprocess.PIPE)
    points=roots[:,:,:2]-origin[:2]
    center=(points.max(axis=(0,1))+points.min(axis=(0,1)))*.5
    span=np.max(points.max(axis=(0,1))-points.min(axis=(0,1)))
    cams=[]
    for az,el,mult in [(65.,-34.,1.47),(-90.,-89.5,1.52)]:
        cam=mujoco.MjvCamera();cam.lookat[:]=[*center,.1];cam.azimuth=az;cam.elevation=el;cam.distance=max(3.8,mult*span+1.35)
        cams.append(cam)
    indices=sorted(set([*range(0,len(roots),5),len(roots)-1]))
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
    for idx in indices:
        r=roots[idx]
        for k,adr in enumerate(env.root_q):
            env.data.qpos[adr:adr+3]=r[k,:3]-origin
            env.data.qpos[adr+3:adr+7]=np.roll(r[k,3:7],1)
        env.data.qpos[env.q]=dof[idx,:,:,0][:,ids]
        env.data.mocap_pos[0]=[*(r[3,:2]-origin[:2]),.006]
        mujoco.mj_forward(env.model,env.data)
        im=Image.new('RGB',(896,326),(24,33,46))
        for j,cam in enumerate(cams):
            renderer.update_scene(env.data,camera=cam)
            im.paste(Image.fromarray(renderer.render()),(j*448,38))
        dr=ImageDraw.Draw(im);ds=np.linalg.norm(r[2,:2]-r[3,:2])
        dr.text((12,10),f"Isaac PhysX | oblique   {idx*.02:.2f} s    box-to-target {ds:.2f} m",font=font,fill='white')
        dr.text((459,10),f"Overhead | {metadata['condition']} | seed {metadata['seed']} / env {metadata['env_index']}",font=font,fill='white')
        ff=im.tobytes();proc.stdin.write(ff)
    proc.stdin.close()
    assert proc.wait()==0
    renderer.close();env.close();os.replace(temp,out)
    return dict(**metadata,trajectory=str(path.relative_to(ROOT)),path=str(out.relative_to(ROOT)),
                frames=len(indices),codec='h264',fps=10,dimensions=[896,326],duration_s=len(indices)/10,
                sha256=hashlib.sha256(out.read_bytes()).hexdigest(),bytes=out.stat().st_size)

def render(job):
    trainer,dev,suite,seed,index=job
    group='native_runs' if suite=='16' else 'author_runs'
    pref=f'{trainer}-{dev}-seed{seed}' if suite=='16' else f'author-{trainer}-trained-{dev}-seed{seed}'
    src=ROOT/group/(pref+'.json')
    while not src.is_file():time.sleep(3)
    content=json.loads(src.read_text());r=(content if suite=='16' else content['rows'])[index]
    row=encode(ROOT/r['trajectory'],dict(suite=suite,condition=f'{trainer} train / {dev} eval',trained_on=trainer,evaluated_on=dev,seed=seed,
           env_index=index,success=r['success'],steps=r['steps'],initial_sha256=r['initial_sha256']))
    (ROOT/'media'/(Path(row['path']).stem+'.json')).write_text(json.dumps(row,indent=2))
    return row

if __name__=='__main__':
    jobs=[(t,d,'16',s,i) for t,d in [('cpu','cpu'),('cpu','xla'),('xla','cpu'),('xla','xla'),('online','xla')] for s,i in [(410,0),(412,1)]]
    jobs += [(t,d,'300',0,0) for t,d in [('cpu','cpu'),('cpu','xla'),('xla','cpu'),('xla','xla')]]
    with ProcessPoolExecutor(max_workers=5,mp_context=get_context('spawn')) as pool:
        values=list(pool.map(render,jobs))
    (ROOT/'media/index.json').write_text(json.dumps(values,indent=2))
