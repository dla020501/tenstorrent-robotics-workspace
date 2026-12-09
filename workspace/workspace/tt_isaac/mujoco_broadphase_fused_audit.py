"""Independent NumPy AABB replay of saved chip broadphase flags."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .decplm_replay_probe import BroadphaseOracle
from .mujoco_g29_status import closed


def audit():
    folder=DATA/'decplm/mujoco-broadphase/fused-v1';path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve independent broadphase audit')
    ref=read_json(folder/'reference.json',{});native=read_json(folder/'native.json',{})
    if (not ref.get('passed') or not native.get('passed') or native.get('state')!='checked'
        or not closed(ref.get('sources_sha256')) or not closed(native.get('sources_sha256'))
        or not closed({c['file']:c['sha256'] for c in ref.get('cases',[])})
        or native.get('outputs_sha256')!={'native-outputs.npz':digest(folder/'native-outputs.npz')}
        or not native.get('trace_allocation_tracking') or native.get('physics_cpu_fallback') is not False
        or native.get('trace_replays')!=434 or not native.get('invalid_input_recovery_verified')
        or [c.get('case') for c in native.get('cases',[])]!=list(range(430))
        or not all(c.get('passed') for c in native['cases'])):raise ValueError('Complete current native broadphase proof required')
    oracle=BroadphaseOracle(DATA/'decplm');cases=[]
    with np.load(folder/'native-outputs.npz') as output:
        expected_keys=set()
        def check(prefix,wanted,invalid=False):
            for key,shape,expected in zip(('pairs','groups','status'),((2402,),(185,),(8,)),[*wanted,np.r_[int(invalid),np.zeros(7)].astype(np.uint32)],strict=True):
                name=prefix+key;expected_keys.add(name);actual=output[name]
                if actual.shape!=shape or actual.dtype!=np.uint32:raise ValueError('Complete raw UINT32 output required')
                np.testing.assert_array_equal(actual,expected)
        for i,spec in enumerate(ref['cases']):
            with np.load(spec['file']) as a:
                values=[a[k] for k in (('geom_xpos','geom_xmat') if 'geom_xpos' in a else ('position','rotation'))]
                wanted=oracle.evaluate(*values)
            if i==0:first=wanted
            check(str(i)+'_',wanted);cases.append(dict(case=i,passed=True))
        for i in range(3):check(f'boundary_{i}_',(np.ones(2402,np.uint32),np.ones(185,np.uint32)),True)
        check('recovery_',first)
        if set(output.files)!=expected_keys:raise ValueError('Unexpected/missing chip outputs')
    write_json(path,dict(passed=True,cases=cases,invalid_inputs_verified=3,invalid_input_recovery_verified=True,
        sources_sha256={**native['sources_sha256'],**{str(p):digest(p) for p in (Path(__file__),folder/'native.json',folder/'native-outputs.npz')}},
        connected_physics_verified=False,speedup_verified=False,checked_at=now()))
    print('FUSED_BROADPHASE_INDEPENDENT_AUDIT_430_PASS',flush=True)


if __name__=='__main__':audit()
