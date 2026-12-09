"""Original C stage snapshots at recorded controlled-NPU inputs for error attribution."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_precision_implicit import effective
STEPS=(35,39,44,61,62)
FIELDS=('qpos','qvel','subtree_com','cinert','cdof','cvel','cdof_dot','qfrc_bias','qfrc_passive','actuator_length','actuator_velocity','actuator_force','qfrc_actuator','qfrc_smooth','qacc_smooth','qfrc_constraint','qacc','geom_xpos','geom_xmat')


def main():
    import mujoco
    assert mujoco.__version__=='3.3.2'
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch16-control-stage-v1';folder.mkdir(parents=True,exist_ok=True);path=folder/'reference.json'
    if path.exists():raise FileExistsError('Preserve error attribution reference')
    source=root/'batch16-control-v2';n=read_json(source/'native.json');diag=read_json(source/'diagnostic.json');assert n['passed'] and diag['passed'] and closed(diag['sources_sha256'])
    sources={**diag['sources_sha256'],str(source/'diagnostic.json'):digest(source/'diagnostic.json'),str(Path(__file__)):digest(__file__)}
    with np.load(root/'batch16-control-v1/schedule.npz') as z:forces={k:z[k].copy() for k in ('qfrc_applied','xfrc_applied')}
    with np.load(root/'precision-implicit-v1/metadata.npz') as z:metadata=z['real'].copy()
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));data=mujoco.MjData(model);records=[]
    for step in STEPS:
        row=n['records'][step];p=source/row['file'];assert digest(p)==row['sha256'];sources[str(p)]=digest(p)
        with np.load(p) as z:initial=z['after_reset'].copy();ctrl=z['controls'].copy();actual=z['state'].copy()
        values={k:[] for k in (*FIELDS,'qM','actuator_moment','implicit_acceleration','next_state')}
        for lane,state in enumerate(initial):
            def setup():
                mujoco.mj_resetData(model,data);data.qpos[:]=state[:57];data.qvel[:]=state[57:111];data.time=state[111];data.ctrl[:]=ctrl[lane];data.qfrc_applied[:]=forces['qfrc_applied'][lane];data.xfrc_applied[:]=forces['xfrc_applied'][lane]
            setup();mujoco.mj_forward(model,data)
            for key in FIELDS:values[key].append(getattr(data,key).copy())
            mass=np.zeros((54,54));mujoco.mj_fullM(model,mass,data.qM);moment=np.zeros((36,54));mujoco.mju_sparse2dense(moment,data.actuator_moment,data.moment_rownnz,data.moment_rowadr,data.moment_colind)
            values['qM'].append(mass);values['actuator_moment'].append(moment)
            matrix,rhs=effective(dict(qM=mass,actuator_moment=moment,qfrc_smooth=data.qfrc_smooth,qfrc_constraint=data.qfrc_constraint),metadata);values['implicit_acceleration'].append(np.linalg.solve(matrix,rhs))
            setup();mujoco.mj_step(model,data);values['next_state'].append(np.r_[data.qpos,data.qvel,data.time])
        file=f'case-{step}.npz';p=folder/file;np.savez_compressed(p,initial=initial,ctrl=ctrl,recorded_native_next=actual,**forces,**{'c_'+k:np.stack(v) for k,v in values.items()});sources[str(p)]=digest(p);records.append(dict(step=step,file=file))
    write_json(path,dict(passed=True,sources_sha256=sources,records=records,environments=80,steps=list(STEPS),fields=list(values),scope='Diagnostic C stage snapshots at recorded NPU states; no CPU physics feedback or trajectory accuracy credit',checked_at=now()));print('CONTROL_STAGE_REFERENCE_PASS',80)

if __name__=='__main__':main()
