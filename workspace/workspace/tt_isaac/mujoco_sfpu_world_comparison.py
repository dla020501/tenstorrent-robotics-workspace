"""Independent C replay for accepted/rejected SFPU variants without erasing failures."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    import mujoco
    assert mujoco.__version__=='3.3.2'
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch-world-v1';path=root/'sfpu-reduce-v1/world-audit.json'
    if path.exists():raise FileExistsError('Preserve SFPU comparison audit')
    names=('sfpu','sfpu_linear','sfpu_search');native={name:read_json(folder/f'{name}.json') for name in names};sources={str(Path(__file__)):digest(__file__)}
    for name,n in native.items():
        assert n['passed'] and n['state']=='executed' and n['steps']==64 and n['initial_cases']==[0,4,8,12] and n['trace_allocation_tracking']
        assert [r['step'] for r in n['records']]==list(range(64))
        sources.update(n['sources_sha256']);sources[str(folder/f'{name}.json')]=digest(folder/f'{name}.json')
        for row in n['records']:sources[str(folder/row['file'])]=row['sha256']
    assert closed(sources)
    model_path=DATA/'decplm/scene-mjx.mjb';sources[str(model_path)]=digest(model_path);model=mujoco.MjModel.from_binary_path(str(model_path));states=[]
    for case in (0,4,8,12):
        p=root/'batch-dynamics-v1'/f'case-{case}.npz';sources[str(p)]=digest(p);d=mujoco.MjData(model)
        with np.load(p) as a:
            for k in ('qpos','qvel','ctrl','qfrc_applied','xfrc_applied'):getattr(d,k)[:]=a['input_'+k]
        states.append(d)
    variants={name:dict(name=name,maximum_qpos_error=0.,maximum_qvel_error=0.,failures=[],steps=64,environments=256,physics_cpu_fallback=False) for name in names}
    for step in range(64):
        for d in states:mujoco.mj_step(model,d)
        for name,n in native.items():
            with np.load(folder/n['records'][step]['file']) as a:value=a['state'].copy()
            assert value.shape==(4,112) and np.isfinite(value).all()
            for e,d in enumerate(states):
                pos=float(abs(value[e,:57]-d.qpos).max());vel=float(abs(value[e,57:111]-d.qvel).max());np.testing.assert_allclose(value[e,111],d.time,rtol=0,atol=1e-15)
                v=variants[name];v['maximum_qpos_error']=max(pos,v['maximum_qpos_error']);v['maximum_qvel_error']=max(vel,v['maximum_qvel_error'])
                if pos>=1e-4 or vel>=1e-3:v['failures'].append(dict(step=step,environment=e,qpos=pos,qvel=vel))
    for v in variants.values():v['trajectory_verified']=not v['failures']
    write_json(path,dict(passed=True,sources_sha256=sources,variants=list(variants.values()),qpos_bound=1e-4,qvel_bound=1e-3,cpu_speedup_verified=False,complete_batched_physics_verified=False,checked_at=now()))
    print('SFPU_VARIANT_AUDIT',[(k,v['trajectory_verified'],v['maximum_qvel_error']) for k,v in variants.items()])


if __name__=='__main__':main()
