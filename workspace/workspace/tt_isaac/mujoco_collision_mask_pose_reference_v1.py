"""Offline original-C kinematics fixtures from audited NPU pre-step states."""
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 import mujoco
 assert mujoco.__version__=='3.3.2'
 root=DATA/'decplm/mujoco-adaptive';folder=root/'collision-mask-world-poses-v1';folder.mkdir(exist_ok=True);path=folder/'reference.json'
 if path.exists():raise FileExistsError(path)
 p=root/'batch16-dd-broadcast-v1/audit.json';a=read_json(p);assert a['passed'] and closed(a['sources_sha256']);hashes={**a['sources_sha256'],str(p):digest(p),str(Path(__file__)):digest(__file__)}
 modelpath=DATA/'decplm/scene-mjx.mjb';hashes[str(modelpath)]=digest(modelpath);m=mujoco.MjModel.from_binary_path(str(modelpath));d=mujoco.MjData(m);records=[]
 for step in range(0,64,8):
  source=root/'batch16-dd-broadcast-v1'/f'step-{step}.npz';hashes[str(source)]=digest(source)
  with np.load(source) as z:states=z['after_reset'].copy()
  positions=[];rotations=[]
  for state in states:
   mujoco.mj_resetData(m,d);d.qpos[:]=state[:57];mujoco.mj_kinematics(m,d);positions.append(d.geom_xpos.copy());rotations.append(d.geom_xmat.copy().reshape(118,3,3))
  p=folder/f'pose-{step}.npz';np.savez_compressed(p,position=np.array(positions,np.float32),rotation=np.array(rotations,np.float32));records.append(dict(step=step,file=p.name,sha256=digest(p)))
 write_json(path,dict(passed=True,sources_sha256=hashes,records=records,environments=128,scope='Offline C kinematics from audited after-reset qpos. Component fixtures only; no runtime CPU physics feedback and not a full-world timing.',checked_at=now()))
if __name__=='__main__':main()
