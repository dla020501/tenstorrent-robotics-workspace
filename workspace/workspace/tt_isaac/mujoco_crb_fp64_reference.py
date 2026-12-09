"""FP64 composite inertia diagnostic fixtures, preserving FP32 stage interfaces."""
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 import jax,mujoco
 jax.config.update('jax_enable_x64',True)
 from mujoco import mjx
 from mujoco.mjx._src import smooth
 root=DATA/'decplm/mujoco-adaptive';folder=root/'crb-fp64-v1';folder.mkdir(exist_ok=True);path=folder/'reference.json'
 if path.exists():raise FileExistsError(path)
 src=root/'batch16-control-stage-v4';p=src/'mass-pipeline-probe-v2.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256'])
 sources={**proof['sources_sha256'],str(p):digest(p),str(Path(__file__)):digest(__file__)}
 cm=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));m=mjx.put_model(cm);d=mjx.make_data(cm)
 fn=jax.jit(lambda ci,cd:smooth.crb(m,d.replace(cinert=ci,cdof=cd)))
 meta=folder/'metadata.npz';np.savez(meta,parent=cm.body_parentid,body=cm.dof_bodyid,ancestor=cm.dof_parentid,armature=cm.dof_armature);sources[str(meta)]=digest(meta)
 records=[]
 for row in read_json(src/'native.json')['records']:
  with np.load(src/row['file']) as z:ci=z['field_cinert'].copy();cd=z['field_cdof'].copy()
  result=[fn(a.astype('float64'),b.astype('float64')) for a,b in zip(ci,cd)]
  file=f"case-{row['step']}.npz";p=folder/file
  np.savez_compressed(p,cinert=ci,cdof=cd,crb=np.stack([x.crb for x in result]),mass=np.stack([x.qM for x in result]))
  sources[str(p)]=digest(p);records.append(dict(step=row['step'],file=file))
 write_json(path,dict(passed=True,sources_sha256=sources,records=records,environments=96,checked_at=now(),scope='FP64 CRB oracle from recorded FP32 cinert/cdof, no trajectory accuracy credit'))
if __name__=='__main__':main()
