"""Unchanged nominal fixed-gain affine-bias actuation metadata."""
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,write_json
from .decplm_parameter_world import digest


def prepare():
    import mujoco
    m=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
    assert m.nu==36 and m.nv==54 and m.na==0 and not m.ntendon and not m.opt.disableflags
    assert (m.actuator_gaintype==0).all() and np.isin(m.actuator_biastype,[0,1]).all() and (m.actuator_dyntype==0).all()
    assert not m.jnt_actfrclimited.any() and not m.body_gravcomp.any()
    real=np.zeros(512);flags=np.zeros(128,dtype='int32')
    real[:288]=np.column_stack([m.actuator_gainprm[:,0],m.actuator_biasprm[:,:3]*(m.actuator_biastype==1)[:,None],m.actuator_ctrlrange,m.actuator_forcerange]).ravel()
    flags[:72]=np.column_stack([m.actuator_ctrllimited,m.actuator_forcelimited]).ravel()
    p=DATA/'decplm/mujoco-adaptive/batch-dynamics-v1/actuation-metadata.npz'
    if p.exists():raise FileExistsError('Preserve original actuation metadata')
    np.savez(p,real=real,flags=flags)
    write_json(p.with_suffix('.json'),dict(passed=True,sources_sha256={str(q):digest(q) for q in (Path(__file__),DATA/'decplm/scene-mjx.mjb',p)},scope='Original nominal fixed gains, affine biases and both original limit types; no activation/tendon/gravity compensation/joint force limits'))

if __name__=='__main__':prepare()
