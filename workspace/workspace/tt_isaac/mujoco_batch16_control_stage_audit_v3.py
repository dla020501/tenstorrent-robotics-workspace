"""Quantify stage errors and effective-system sensitivity; no physics correctness credit."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_precision_implicit import effective


def main():
    folder=DATA/'decplm/mujoco-adaptive/batch16-control-stage-v3';path=folder/'audit.json';n=read_json(folder/'native.json');r=read_json(folder/'reference.json')
    if path.exists():raise FileExistsError('Preserve stage attribution')
    assert n['passed'] and closed(n['sources_sha256']) and n['trace_allocation_tracking'];sources={**n['sources_sha256'],str(folder/'native.json'):digest(folder/'native.json'),str(Path(__file__)):digest(__file__)}
    with np.load(folder.parent/'precision-implicit-v1/metadata.npz') as z:metadata=z['real'].copy()
    records=[]
    for row,ref in zip(n['records'],r['records'],strict=True):
        assert row['step']==ref['step'] and row['reproduces_trajectory_bits'];p=folder/row['file'];assert digest(p)==row['sha256'];sources[str(p)]=digest(p)
        with np.load(p) as z:actual={k:z[k].copy() for k in z.files}
        with np.load(folder/ref['file']) as z:cpu={k:z[k].copy() for k in z.files}
        assert actual['state'].tobytes()==cpu['recorded_native_next'].tobytes()
        fields={}
        for k,v in actual.items():
            if not k.startswith('field_') or 'c_'+k[6:] not in cpu:continue
            name=k[6:];expected=cpu['c_'+name];assert v.size==expected.size
            fields[name]=np.max(abs(v.reshape(16,-1)-expected.reshape(16,-1)),axis=1).tolist()
        for lane in (2,6):
            keys=('qM','actuator_moment','qfrc_smooth','qfrc_constraint');c={k:cpu['c_'+k][lane] for k in keys};d={k:actual['field_'+k][lane] if k!='qfrc_constraint' else actual['solved_2'][lane] for k in keys}
            def solve(values):matrix,rhs=effective(values,metadata);return np.linalg.solve(matrix,rhs)
            baseline=solve(c);candidate=solve(d);np.testing.assert_allclose(candidate,actual['implicit_raw'][lane,:54],rtol=1e-10,atol=1e-9)
            changes={}
            for key in keys:
                v=dict(c);v[key]=d[key];delta=(solve(v)-baseline)*.005;changes[key]=dict(velocity_difference=float(abs(delta).max()),dof=int(abs(delta).argmax()))
            for key,sign in (('qfrc_bias',-1),('qfrc_passive',1),('qfrc_actuator',1)):
                v=dict(c);v['qfrc_smooth']=c['qfrc_smooth']+sign*(actual['field_'+key][lane]-cpu['c_'+key][lane]);delta=(solve(v)-baseline)*.005;changes[key]=dict(velocity_difference=float(abs(delta).max()),dof=int(abs(delta).argmax()))
            delta=(candidate-baseline)*.005;records.append(dict(step=row['step'],lane=lane,field_errors={k:v[lane] for k,v in fields.items()},implicit_velocity_difference=float(abs(delta).max()),implicit_dof=int(abs(delta).argmax()),single_component_substitutions=changes))
    write_json(path,dict(passed=True,sources_sha256=sources,records=records,environments=len(n['records'])*16,reproduces_recorded_native_bits=True,implicit_solve_matches_float_inputs=True,trajectory_accuracy_verified=False,scope='Single-field substitution sensitivity is diagnostic, not independent causal attribution or physics proof; no CPU feedback to engine',checked_at=now()))
    print('CONTROL_STAGE_ATTRIBUTION',[(r['step'],r['lane'],r['implicit_velocity_difference'],sorted(r['single_component_substitutions'].items(),key=lambda kv:-kv[1]['velocity_difference'])[:2]) for r in records])

if __name__=='__main__':main()
