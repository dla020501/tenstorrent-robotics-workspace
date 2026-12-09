"""Original C future-trajectory candidate coverage for missing provider planning."""
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .decplm_replay_probe import BroadphaseOracle


def prepare():
    import mujoco
    assert mujoco.__version__=='3.3.2'
    root=DATA/'decplm';base=root/'mujoco-adaptive';folder=base/'batch16-distinct-v1';path=folder/'coverage.json'
    if path.exists():raise FileExistsError('Preserve full C coverage plan')
    supported={'g0','g14','g5','g19'};sources={str(__file__):digest(__file__)}
    p=base/'cad-extended-scene-v1/contract.json';sources[str(p)]=digest(p);supported.update(s['group'] for s in read_json(p)['groups'])
    for name in ('nativeccd-noc-scene-v1','cad-legacy-scene-v1','nativeccd-scene-v1','nativeccd-box-scene-v1'):
        p=base/name/'contract.json';sources[str(p)]=digest(p);supported.update(s['group'] for s in read_json(p)['cases'])
    p=base/'batch-extra-contacts-v1/reference.json';sources[str(p)]=digest(p);supported.update(g['group'] for g in read_json(p)['groups'])
    assert len(supported)==51
    schema=read_json(root/'runtime/schema.json');model=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));oracle=BroadphaseOracle(root);records=[];missing={};arrays={}
    for e,i in enumerate(range(0,64,4)):
        d=mujoco.MjData(model);p=base/'batch-dynamics-v1'/f'case-{i}.npz';sources[str(p)]=digest(p)
        with np.load(p) as a:
            for k in ('qpos','qvel','ctrl','qfrc_applied','xfrc_applied'):getattr(d,k)[:]=a['input_'+k]
        for step in range(64):
            mujoco.mj_kinematics(model,d);position=d.geom_xpos.astype('float32');rotation=d.geom_xmat.reshape(118,3,3).astype('float32');_,flags=oracle.evaluate(position,rotation)
            groups=[g['id'] for g,f in zip(schema['groups'],flags,strict=True) if f];unknown=[g for g in groups if g not in supported]
            for g in unknown:missing.setdefault(g,[]).append(dict(environment=e,step=step))
            arrays[f'position-{e}-{step}']=position;arrays[f'rotation-{e}-{step}']=rotation
            records.append(dict(environment=e,step=step,active=groups,missing=unknown));mujoco.mj_step(model,d)
    p=folder/'coverage-geometry.npz';np.savez_compressed(p,**arrays);sources[str(p)]=digest(p)
    for p in (root/'scene-mjx.mjb',root/'runtime/schema.json'):sources[str(p)]=digest(p)
    report=dict(passed=True,records=records,missing_groups={k:dict(schema=next(g for g in schema['groups'] if g['id']==k),witnesses=v) for k,v in missing.items()},sources_sha256=sources,scope='Independent C coverage planning only; no NPU provider/trajectory validation credit',checked_at=now());write_json(path,report);print('BATCH_WORLD_REQUIRED_PROVIDERS',[(g,len(v)) for g,v in missing.items()],flush=True)

if __name__=='__main__':prepare()
