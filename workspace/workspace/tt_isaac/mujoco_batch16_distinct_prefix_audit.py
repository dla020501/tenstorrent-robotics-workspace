"""Independent C check of the retained five-step prefix before unsupported g49."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    import mujoco
    assert mujoco.__version__=='3.3.2'
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch16-distinct-v1';path=folder/'prefix-audit.json';n=read_json(folder/'native.json')
    if path.exists():raise FileExistsError('Preserve failed prefix diagnostic')
    assert not n['passed'] and n['state']=='failed' and n['error']=='ValueError: Unsupported active collision group g49' and closed(n['sources_sha256'])
    assert n['initial_cases']==list(range(0,64,4)) and [r['step'] for r in n['records']]==list(range(5))
    hashes={**n['sources_sha256'],str(folder/'native.json'):digest(folder/'native.json'),str(Path(__file__)):digest(__file__)}
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));states=[];records=[]
    for case in n['initial_cases']:
        d=mujoco.MjData(model)
        with np.load(root/'batch-dynamics-v1'/f'case-{case}.npz') as z:
            for k in ('qpos','qvel','ctrl','qfrc_applied','xfrc_applied'):getattr(d,k)[:]=z['input_'+k]
        states.append(d)
    for row in n['records']:
        p=folder/row['file'];assert digest(p)==row['sha256'];hashes[str(p)]=digest(p)
        with np.load(p) as z:v=z['state'].copy()
        for lane,d in enumerate(states):
            mujoco.mj_step(model,d);pos=float(abs(v[lane,:57]-d.qpos).max());vel=float(abs(v[lane,57:111]-d.qvel).max());assert abs(v[lane,111]-d.time)<1e-15
            records.append(dict(step=row['step'],lane=lane,qpos=pos,qvel=vel,passed=pos<1e-4 and vel<1e-3))
    write_json(path,dict(passed=all(r['passed'] for r in records),sources_sha256=hashes,records=records,maximum_qpos_error=max(r['qpos'] for r in records),maximum_qvel_error=max(r['qvel'] for r in records),scope='Only five completed steps; native 64-step attempt remains failed for missing g49',checked_at=now()))
    print('DISTINCT_PREFIX',all(r['passed'] for r in records),max(r['qpos'] for r in records),max(r['qvel'] for r in records))

if __name__=='__main__':main()
