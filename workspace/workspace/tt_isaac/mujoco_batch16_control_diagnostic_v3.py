"""Audit reset isolation independently, then shadow the failed control trajectory lanes."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    import mujoco
    assert mujoco.__version__=='3.3.2'
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch16-control-v3';reference=root/'batch16-control-v1';path=folder/'diagnostic.json';n=read_json(folder/'native.json');a=read_json(folder/'audit.json')
    if path.exists():raise FileExistsError('Preserve controlled trajectory diagnostic')
    assert n['passed'] and closed(n['sources_sha256']) and not a['passed'] and a['state']=='failed' and closed(a['sources_sha256'])
    sources={**a['sources_sha256'],str(folder/'audit.json'):digest(folder/'audit.json'),str(Path(__file__)):digest(__file__)}
    with np.load(reference/'schedule.npz') as z:s={k:z[k].copy() for k in z.files}
    with np.load(reference/'cpu.npz') as z:cpu=z['state'].copy()
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));d=mujoco.MjData(model);records=[];previous=s['initial'];events=0
    for row in n['records']:
        p=folder/row['file'];assert digest(p)==row['sha256'];sources[str(p)]=digest(p);step=row['step']
        with np.load(p) as z:v={k:z[k].copy() for k in z.files}
        mask=s['reset_masks'][step].astype(bool);events+=int(mask.sum())
        assert v['before_reset'].tobytes()==previous.tobytes() and v['after_reset'][~mask].tobytes()==previous[~mask].tobytes() and v['after_reset'][mask].tobytes()==s['reset_states'][step][mask].tobytes() and v['controls'].tobytes()==s['controls'][step].tobytes()
        for lane in (2,6):
            before=v['after_reset'][lane];mujoco.mj_resetData(model,d);d.qpos[:]=before[:57];d.qvel[:]=before[57:111];d.time=before[111];d.ctrl[:]=s['controls'][step,lane];d.qfrc_applied[:]=s['qfrc_applied'][lane];d.xfrc_applied[:]=s['xfrc_applied'][lane];mujoco.mj_step(model,d)
            actual=v['state'][lane,57:111];local=actual-d.qvel;global_error=actual-cpu[step,lane,57:111]
            records.append(dict(step=step,lane=lane,local_velocity_error=float(abs(local).max()),local_dof=int(abs(local).argmax()),global_velocity_error=float(abs(global_error).max()),global_dof=int(abs(global_error).argmax()),iterations=int(v['iterations'][lane]),contacts=d.ncon,geom_pairs=d.contact.geom[:d.ncon].tolist(),local_errors=local.tolist()))
        previous=v['state']
    assert events==24
    write_json(path,dict(passed=True,sources_sha256=sources,records=records,reset_events=24,reset_lanes=16,reset_isolation_bit_exact=True,control_inputs_bit_exact=True,trajectory_accuracy_verified=False,scope='Reset/input isolation is verified; failed trajectory accuracy remains failed. CPU shadows are diagnostic only and never feed NPU state.',checked_at=now()))
    print('CONTROL_DIAGNOSTIC', [{k:r[k] for k in ('step','lane','local_velocity_error','local_dof','global_velocity_error','global_dof')} for r in sorted(records,key=lambda r:-r['local_velocity_error'])[:8]])

if __name__=='__main__':main()
