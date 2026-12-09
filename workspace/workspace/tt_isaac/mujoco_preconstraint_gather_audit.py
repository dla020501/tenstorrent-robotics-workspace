"""Audit saved physical gather outputs against full original contact arrays."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_preconstraint_gather import FIELDS


def audit():
    folder=DATA/'decplm/mujoco-adaptive/preconstraint-gather-v1'
    path=folder/'gather-v2-audit.json'
    if path.exists():raise FileExistsError('Preserve independent audit')
    native=read_json(folder/'gather-v2-native.json',{})
    reference=read_json(folder/'reference.json',{})
    report=dict(passed=False,cases=[],boundaries=[],connected_physics_verified=False,speedup_verified=False)
    try:
        assert native.get('passed') and native.get('state')=='checked'
        assert [r['case'] for r in native['cases']]==list(range(33))
        sources={**native['sources_sha256'],**reference['sources_sha256'],**reference['inputs_sha256'],
                 **{str(folder/k):v for k,v in reference['outputs_sha256'].items()},
                 **{str(folder/k):v for k,v in native['outputs_sha256'].items()}}
        assert closed(sources)
        schema=read_json(DATA/'decplm/runtime/schema.json')
        source=DATA/'decplm/mujoco-adaptive/allrows-solver-v2'
        with np.load(folder/'metadata.npz') as a:static={k:a[k].copy() for k in a.files}
        for i in range(33):
            with np.load(source/f'case-{i}-constraint-inputs.npz') as a:
                full={**static,**{k:a[str(schema['names']['contact.'+k])].copy() for k in FIELDS[:3]}}
            with np.load(folder/f'case-{i}-inputs.npz') as a:mapping=a['mapping'].copy();count=int(a['13'])
            # Derive selection independently from full distances and static margins.
            active=np.flatnonzero(full['dist']<full['includemargin'])
            assert len(active)==count and count<=64
            np.testing.assert_array_equal(mapping,np.pad(active,(0,64-count)))
            with np.load(folder/f'gather-v2-native-{i}.npz') as a:
                np.testing.assert_array_equal(a['status'],[0,count,0,0,0,0,0,0])
                for k in FIELDS:np.testing.assert_array_equal(a[k],full[k][mapping])
            report['cases'].append(dict(case=i,passed=True))
        names=['empty','capacity','overflow','invalid-index','fallback','nonfinite-dist','nonfinite-pos','nonfinite-frame']
        assert [v['name'] for v in native['boundaries']]==names
        for name in names:
            with np.load(folder/f'gather-v2-boundary-{name}.npz') as a:
                if name in ('empty','capacity'):
                    count=0 if name=='empty' else 64
                    mapping=np.zeros(64,dtype=np.int32) if count==0 else np.linspace(0,12494,64,dtype=np.int32)
                    np.testing.assert_array_equal(a['mapping'],mapping)
                    np.testing.assert_array_equal(a['status'],[0,count,0,0,0,0,0,0])
                    for k in FIELDS:np.testing.assert_array_equal(a[k],full[k][mapping])
                else:
                    np.testing.assert_array_equal(a['status'],[1,65 if name=='overflow' else 1,0,0,0,0,0,0])
                    for k in FIELDS[:-1]:assert np.isnan(a[k]).all(),(name,k)
            report['boundaries'].append(dict(name=name,passed=True))
        with np.load(folder/'gather-v2-recovery.npz') as a:
            np.testing.assert_array_equal(a['status'],[0,1,0,0,0,0,0,0])
            for k in FIELDS:np.testing.assert_array_equal(a[k],np.repeat(full[k][:1],64,axis=0))
        report.update(passed=True,recovery_verified=True,sources_sha256={**sources,**{str(p):digest(p) for p in (Path(__file__),folder/'gather-v2-native.json',folder/'reference.json',DATA/'decplm/runtime/schema.json')}})
    except BaseException as error:
        report['error']=f'{type(error).__name__}: {error}';raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('SELECTED_CONTACT_GATHER_AUDIT_PASS',len(report['cases']),len(report['boundaries']),flush=True)


if __name__=='__main__':audit()
