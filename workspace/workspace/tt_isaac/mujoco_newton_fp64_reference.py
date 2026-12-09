"""FP64 CPU oracle for device compact Newton assembly, initial/final states."""
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
 import jax,mujoco
 jax.config.update('jax_enable_x64',True)
 from mujoco import mjx
 from .mujoco_newton_split import programs
 root=DATA/'decplm/mujoco-adaptive';src=root/'batch16-control-stage-v2';folder=root/'newton-fp64-v1';folder.mkdir(exist_ok=True);path=folder/'reference.json'
 if path.exists():raise FileExistsError('Preserve reference')
 audit=read_json(src/'precision-audit.json');assert audit['passed'] and closed(audit['sources_sha256'])
 sources={**audit['sources_sha256'],str(src/'precision-audit.json'):digest(src/'precision-audit.json'),str(Path(__file__)):digest(__file__)}
 model=mjx.put_model(mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb')));linear,search=programs(model);linear=jax.jit(linear,backend='cpu');search=jax.jit(search,backend='cpu');records=[]
 for row in read_json(src/'native.json')['records']:
  with np.load(src/row['file']) as z:v={k:z[k].copy() for k in z.files}
  for state in ('initial','final'):
   values=[v[k].astype('float32') for k in ('field_qacc_smooth' if state=='initial' else 'solved_0','field_qM','field_qfrc_smooth','friction','efc_J','efc_D','efc_aref')]
   results=[]
   for lane in range(16):
    a,m,s,f,j,d,r=[x[lane].astype('float64') for x in values];inputs=[a,m,s,v['field_qacc_smooth'][lane].astype('float64'),f,j,d,r]
    matrix,gradient=map(np.asarray,linear(*inputs));out=list(map(np.asarray,search(np.zeros(54),*inputs)))
    results.append((matrix,gradient,out[1],out[2]))
   fields={f'input_{i}':x for i,x in enumerate(values)}
   fields.update({name:np.stack([r[i] for r in results]) for i,name in enumerate(('matrix','gradient','force','reaction'))})
   p=folder/f"case-{row['step']}-{state}.npz";np.savez_compressed(p,**fields);sources[str(p)]=digest(p);records.append(dict(step=row['step'],state=state,file=p.name,sha256=digest(p)))
 write_json(path,dict(passed=True,checked_at=now(),sources_sha256=sources,records=records,environments=160,impratio=float(model.opt.impratio),scope='Same NPU inputs; FP64 CPU oracle only, not production physics'))
 print('FP64_REFERENCE_PASS',len(records)*16,flush=True)

if __name__=='__main__':main()
