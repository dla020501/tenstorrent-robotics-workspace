"""Original C actuation at every distinct-trajectory private FP64 state."""
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    import mujoco
    assert mujoco.__version__=='3.3.2'
    root=DATA/'decplm/mujoco-adaptive';folder=root/'private-actuation-v1';folder.mkdir(parents=True,exist_ok=True);path=folder/'reference.json'
    if path.exists():raise FileExistsError('Preserve private actuation reference')
    source=root/'batch16-distinct-v2';n=read_json(source/'native.json');assert n['passed'] and closed(n['sources_sha256'])
    sources={**n['sources_sha256'],str(source/'native.json'):digest(source/'native.json'),str(Path(__file__)):digest(__file__)}
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));joints=model.actuator_trnid[:,0];assert np.all(model.actuator_trntype==0) and np.all(model.jnt_type[joints]==3) and np.all(model.actuator_gear[:,0]==1) and np.all(model.actuator_gear[:,1:]==0) and len(set(model.jnt_dofadr[joints].tolist()))==36
    mapping=np.zeros(128,np.int32);mapping[:36]=model.jnt_qposadr[joints];mapping[64:100]=model.jnt_dofadr[joints]
    with np.load(root/'batch-dynamics-v1/actuation-metadata.npz') as z:real=z['real'].copy();flags=z['flags'].copy()
    p=folder/'metadata.npz';np.savez_compressed(p,real=real,flags=flags,mapping=mapping);sources[str(p)]=digest(p)
    initial=[];ctrl=[]
    for case in n['initial_cases']:
        with np.load(root/'batch-dynamics-v1'/f'case-{case}.npz') as z:initial.append(np.r_[z['input_qpos'].astype('float64'),z['input_qvel'].astype('float64'),0.]);ctrl.append(z['input_ctrl'].copy())
    initial=np.stack(initial);ctrl=np.stack(ctrl);records=[];data=mujoco.MjData(model);previous=initial
    for row in n['records']:
        force=[];general=[];length=[];velocity=[]
        for lane,state in enumerate(previous):
            mujoco.mj_resetData(model,data);data.qpos[:]=state[:57];data.qvel[:]=state[57:111];data.time=state[111];data.ctrl[:]=ctrl[lane]
            mujoco.mj_fwdPosition(model,data);mujoco.mj_fwdVelocity(model,data);mujoco.mj_fwdActuation(model,data)
            np.testing.assert_array_equal(data.actuator_length,state[mapping[:36]]);np.testing.assert_array_equal(data.actuator_velocity,state[57+mapping[64:100]])
            force.append(data.actuator_force.copy());general.append(data.qfrc_actuator.copy());length.append(data.actuator_length.copy());velocity.append(data.actuator_velocity.copy())
        file=f"case-{row['step']}.npz";p=folder/file;np.savez_compressed(p,state=previous,ctrl=ctrl,force=np.stack(force),generalized=np.stack(general),length=np.stack(length),velocity=np.stack(velocity));sources[str(p)]=digest(p);records.append(dict(step=row['step'],file=file))
        p=source/row['file'];assert digest(p)==row['sha256'];sources[str(p)]=digest(p)
        with np.load(p) as z:previous=z['state'].copy()
    write_json(path,dict(passed=True,sources_sha256=sources,records=records,environments=1024,unit_gear_hinge_actuators=36,distinct_initial_states=16,checked_at=now()));print('PRIVATE_ACTUATION_REFERENCE_PASS')

if __name__=='__main__':main()
