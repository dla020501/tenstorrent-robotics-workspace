"""Audit eager and traced batch16 articulated results against batch4 and inputs."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    root=DATA/'decplm/mujoco-adaptive';path=root/'batch16-dynamics-trace-v2/audit.json'
    if path.exists():raise FileExistsError('Preserve audit')
    sources={str(Path(__file__)):digest(__file__)};records=[];order=[p*4+v for v in range(4) for p in range(18)];reference=read_json(root/'batch-dynamics-v1/reference.json')
    for name in ('batch16-dynamics-v2','batch16-dynamics-trace-v2'):
        folder=root/name;p=folder/'native.json';a=read_json(p);assert a['passed'] and a['state']=='checked' and closed(a['sources_sha256']) and a['environments']==80 and a['distinct_cases']==72 and a['bit_exact_batch4']
        sources.update(a['sources_sha256']);sources[str(p)]=digest(p);allcases=set();fields=None
        assert [r['start'] for r in a['records']]==[0,16,32,48,64]
        for r in a['records']:
            assert r['passed'] and r['bit_exact'] and r['cases']==[order[(r['start']+e)%72] for e in range(16)];allcases.update(r['cases'])
            actual=folder/r['file'];baseline=folder/r['baseline'];assert digest(actual)==r['sha256'] and digest(baseline)==r['baseline_sha256'];sources[str(actual)]=digest(actual);sources[str(baseline)]=digest(baseline)
            with np.load(actual) as z,np.load(baseline) as old:
                assert set(z.files)==set(old.files) and len(z.files)==36
                if fields is None:fields=sorted(z.files)
                assert sorted(z.files)==fields
                for k in fields:assert z[k].shape[0]==16 and z[k].shape==old[k].shape and z[k].dtype==old[k].dtype and np.isfinite(z[k]).all() and z[k].tobytes()==old[k].tobytes(),k
                for lane,case in enumerate(r['cases']):
                    p=root/'batch-dynamics-v1'/reference['cases'][case]['file'];assert digest(p)==reference['cases'][case]['sha256']
                    with np.load(p) as original:
                        initial=np.r_[original['input_qpos'].astype('float64'),original['input_qvel'].astype('float64'),0.]
                        assert z['private_after'][lane].tobytes()==initial.tobytes()
                        for k in ('ctrl','qfrc_applied','xfrc_applied'):assert z[k][lane].tobytes()==original['input_'+k].astype(z[k].dtype).tobytes()
                assert (z['mass_raw'][:,54:]==0).all()
        assert allcases==set(range(72))
        if 'trace' in name:assert a['trace_allocation_tracking'] and a['captured_programs']==6 and a['trace_replays']==[5]*6
        records.append(dict(mode='traced' if 'trace' in name else 'eager',environments=80,distinct_cases=72,fields=fields,bit_exact_batch4=True,private_state_unchanged=True))
    write_json(path,dict(passed=True,sources_sha256=sources,records=records,batch_size=16,environments=160,distinct_cases=72,captured_programs=6,trace_replays=[5]*6,checked_at=now(),complete_batched_physics_verified=False,cpu_speedup_verified=False,scope='Articulated dynamics only; no batch16 contact solve, integration trajectory, throughput or task-success claim'))
    print('BATCH16_DYNAMICS_AUDIT_PASS',160,36)

if __name__=='__main__':main()
