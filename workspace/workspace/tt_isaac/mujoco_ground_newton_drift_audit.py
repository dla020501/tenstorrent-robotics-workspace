"""Compare the failed ground candidate with saved baseline and local original C."""
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def audit():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned original C required')
    root=DATA/'decplm';folder=root/'mujoco-adaptive/ground-newton-split-connected-v1'
    baseline=root/'mujoco-adaptive/broadphase-fused-connected-v1';path=folder/'drift-diagnostic.json'
    if path.exists():raise FileExistsError('Preserve drift diagnosis')
    n=read_json(folder/'native.json');b=read_json(baseline/'native.json');c=read_json(folder/'contract.json')
    if n['state']!='failed' or not b['passed'] or not closed(c['sources_sha256']):raise ValueError('Current failed candidate and passed baseline required')
    model=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
    sources=[Path(__file__),root/'scene-mjx.mjb',folder/'native.json',folder/'contract.json',baseline/'native.json',folder/'continuation-2.npz']
    with np.load(folder/'continuation-2.npz') as a:ctrl=a['initial_ctrl'].copy()
    differences=[]
    for index in range(64):
        file=f'continuation-2-{index:03d}.npz';sources.extend((folder/file,baseline/file))
        with np.load(folder/file) as x,np.load(baseline/file) as y:
            errors={k:float(abs(x[k]-y[k]).max()) for k in ('qpos','qvel')}
        if any(errors.values()):differences.append(dict(index=index,errors=errors))
    local=[]
    for index in (6,46,56,63):
        with np.load(folder/f'continuation-2-{index-1:03d}.npz') as a:previous={k:a[k].copy() for k in ('qpos','qvel','private_f64_state')}
        with np.load(folder/f'continuation-2-{index:03d}.npz') as a:actual={k:a[k].copy() for k in ('qpos','qvel','qacc')}
        for precision in ('public','private'):
            d=mujoco.MjData(model);d.ctrl[:]=ctrl
            d.qpos[:]=previous['qpos'] if precision=='public' else previous['private_f64_state'][:57]
            d.qvel[:]=previous['qvel'] if precision=='public' else previous['private_f64_state'][57:111]
            mujoco.mj_step(model,d)
            errors={k:float(abs(actual[k]-getattr(d,k)).max()) for k in actual}
            local.append(dict(index=index,start_state=precision,errors=errors))
    report=dict(state='diagnosed',candidate_passed=False,first_changed_index=differences[0]['index'],
        trajectory_differences=differences,local_c_replays=local,failed_attempt=n['last_attempt'],
        sources_sha256={str(p):digest(p) for p in sources},checked_at=now(),
        scope='Local C starts from saved candidate states only for diagnosis; no CPU correction enters any NPU state')
    write_json(path,report)
    print('GROUND_DRIFT_FIRST_CHANGE',report['first_changed_index'],'FAILED_LOCAL_C',local[-1]['errors'],flush=True)


if __name__=='__main__':audit()
