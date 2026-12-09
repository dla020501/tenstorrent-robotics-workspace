"""Original C one-step shadows from recorded NPU states; diagnostic only."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    import mujoco
    assert mujoco.__version__=='3.3.2'
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch16-distinct-v2';path=folder/'diagnostic.json';n=read_json(folder/'native.json')
    if path.exists():raise FileExistsError('Preserve diagnostic')
    assert n['passed'] and closed(n['sources_sha256']);hashes={**n['sources_sha256'],str(folder/'native.json'):digest(folder/'native.json'),str(Path(__file__)):digest(__file__)}
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));reference=mujoco.MjData(model);shadow=mujoco.MjData(model);lane=14;case=n['initial_cases'][lane]
    with np.load(root/'batch-dynamics-v1'/f'case-{case}.npz') as z:
        for d in (reference,shadow):
            for k in ('qpos','qvel','ctrl','qfrc_applied','xfrc_applied'):getattr(d,k)[:]=z['input_'+k]
    previous=np.r_[reference.qpos,reference.qvel,reference.time];records=[]
    for row in n['records']:
        p=folder/row['file'];assert digest(p)==row['sha256'];hashes[str(p)]=digest(p)
        with np.load(p) as z:actual=z['state'][lane].copy();iterations=int(z['iterations'][lane]);mask=bool(z['full_mask'][lane])
        mujoco.mj_resetData(model,shadow);shadow.qpos[:]=previous[:57];shadow.qvel[:]=previous[57:111];shadow.time=previous[111];shadow.ctrl[:]=reference.ctrl;shadow.qfrc_applied[:]=reference.qfrc_applied;shadow.xfrc_applied[:]=reference.xfrc_applied
        mujoco.mj_step(model,shadow);mujoco.mj_step(model,reference)
        error=actual[57:111]-reference.qvel;local=actual[57:111]-shadow.qvel
        records.append(dict(step=row['step'],velocity_error=float(abs(error).max()),dof=int(abs(error).argmax()),local_velocity_error=float(abs(local).max()),local_dof=int(abs(local).argmax()),local_errors=local.tolist(),iterations=iterations,full_mask=mask,reference_contacts=reference.ncon,shadow_contacts=shadow.ncon,shadow_geom_pairs=shadow.contact.geom[:shadow.ncon].tolist(),shadow_distances=shadow.contact.dist[:shadow.ncon].tolist()))
        previous=actual
    write_json(path,dict(passed=True,sources_sha256=hashes,lane=lane,case=case,records=records,scope='CPU shadow starts from recorded NPU state only for diagnosis; never feeds state back to NPU physics',checked_at=now()))
    print('DISTINCT_DIAGNOSTIC',sorted(records,key=lambda r:-r['local_velocity_error'])[:4])

if __name__=='__main__':main()
