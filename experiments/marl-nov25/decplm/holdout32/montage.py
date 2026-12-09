"""Render all 32 measured episodes as linked plan-view FK trajectories and clearance graphs."""
import argparse
import itertools
import json
from pathlib import Path
import sys
import subprocess
import mujoco
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial import ConvexHull
from decplm_mujoco.env import MuJoCoVectorEnv
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from score import clearance,score

W,H=224,164
HEADER=60
TOP_BG=(22,31,35)
TEXT=(222,230,228)
MUTED=(163,177,170)
BLUE=(116,180,238);TEAL=(90,197,173);AMBER=(236,170,93)
FONT=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12)
BOLD=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',13)
TITLE=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',20)
CORNERS=np.array(list(itertools.product([-.2667,.2667],[-.1905,.1905],[0.,.7])))

def data(env,directory):
    states=np.load(directory/'state.npz')['qpos']
    trajectory=json.loads((directory/'measurements.json').read_text())
    metric=score(directory)
    floor=clearance(trajectory)
    world=env.data[0]
    chains=[]
    for robot in ['robot0/','robot1/']:
        chain=[]
        for leg in ['FL','FR','RL','RR']:
            chain.append([env.model.body(robot+leg+'_'+name).id for name in ['hip','thigh','calf','foot']])
        chain.append([env.model.body(robot+n).id for n in ['base','Link1','Link2','Link3','Link4','Link5','ContactPad']])
        chain.append([env.model.body(robot+n).id for n in ['FL_hip','FR_hip','RR_hip','RL_hip','FL_hip']])
        chains.append(chain)
    poses=[]
    for state in states:
        world.qpos[:]=state;mujoco.mj_kinematics(env.model,world)
        body=world.xpos[env.box_id].copy()
        vertices=(body+CORNERS@world.xmat[env.box_id].reshape(3,3).T)[:,:2]
        hull=vertices[ConvexHull(vertices).vertices]
        lines=[[world.xpos[index,:2].copy() for index in chain] for chain in chains]
        poses.append((body[:2],hull,lines))
    return poses,np.array([p[0] for p in poses]),floor,metric

def tile(row,frame):
    poses,trail,floor,metric=row
    out=Image.new('RGB',(W,H),TOP_BG);draw=ImageDraw.Draw(out)
    frame=min(frame,len(poses)-1)
    loc,box,agents=poses[frame]
    def points(xy):
        return [tuple(p) for p in np.rint((xy-loc)*np.array([63,-63])+[W/2,74]).astype(int)]
    if frame>0:draw.line(points(trail[:frame+1]),fill=(91,97,81),width=2)
    draw.polygon(points(box),fill=(117,84,52),outline=AMBER,width=1)
    for chains,color in zip(agents,[BLUE,TEAL]):
        for j,chain in enumerate(chains):
            pts=points(chain)
            if j==5:draw.polygon(pts,fill=color,outline=color)
            else:draw.line(pts,fill=color,width=3 if j==4 else 2)
    draw.rectangle((0,0,W,21),fill=(30,41,44))
    draw.text((6,3),str(metric['seed']),fill=TEXT,font=BOLD)
    draw.text((73,3),'PASS' if metric['local_success'] else 'FAIL',fill=TEAL if metric['local_success'] else AMBER,font=BOLD)
    zidx=min(5*frame,len(floor)-1)
    draw.text((135,4),f'{100*floor[zidx]:+.1f} cm',fill=TEXT,font=FONT)
    draw.rectangle((0,128,W,162),fill=(17,24,28))
    n=len(floor)
    xs=np.arange(0,n,5);ys=156-np.clip(floor[xs],-.02,.20)*135
    xpix=4+xs*(W-8)/699
    end=min(frame,len(xs)-1)
    draw.line([(4,153),(W-4,153)],fill=(165,118,74))
    pts=[(float(x),float(y)) for x,y in zip(xpix[:end+1],ys[:end+1])]
    if len(pts)>1:draw.line(pts,fill=TEAL,width=2)
    draw.rectangle((0,0,W-1,H-1),outline=(73,86,88))
    return out

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    env=MuJoCoVectorEnv(1,training=False,low_noise=False)
    try:rows=[data(env,args.directory/str(seed)) for seed in range(61000,61032)]
    finally:env.close()
    target=args.directory.parent.parent/(args.directory.name+'.mp4')
    writer=subprocess.Popen(['ffmpeg','-y','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W*8}x{HEADER+H*4}','-r','10','-i','-','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],stdin=subprocess.PIPE)
    try:
        for frame in range(140):
            img=Image.new('RGB',(W*8,HEADER+H*4),(13,21,24));head=ImageDraw.Draw(img)
            tr,ev=args.directory.name.split('--')
            head.text((10,4),f'decPLM   /   {tr} training  →  {ev} inference     |     32 paired holdout seeds     |     t = {(.02+.1*frame):05.2f} s',font=TITLE,fill=TEXT)
            head.text((11,33),'Recorded CPU PhysX joints, top-down view centered on payload. Blue / teal: robots. Amber: collision-box footprint. Lower graph: measured lowest corner height (2 cm threshold). PASS / FAIL: final 14 s local criterion.',font=FONT,fill=MUTED)
            for i,row in enumerate(rows):img.paste(tile(row,frame),(W*(i%8),HEADER+H*(i//8)))
            writer.stdin.write(img.tobytes())
            if frame==80:img.save(target.with_suffix('.png'))
    finally:writer.stdin.close()
    if writer.wait()!=0:raise RuntimeError('FFmpeg failed')

if __name__=='__main__':
    main()
