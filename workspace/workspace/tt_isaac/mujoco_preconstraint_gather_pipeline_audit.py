"""Independent original-row audit of selected-contact constraint pipeline."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def audit():
    folder=DATA/'decplm/mujoco-adaptive/preconstraint-gather-v1';path=folder/'pipeline-audit.json'
    if path.exists():raise FileExistsError('Preserve pipeline audit')
    report=dict(passed=False,cases=[],connected_physics_verified=False,speedup_verified=False)
    try:
        native=read_json(folder/'pipeline-native.json',{})
        assert native.get('passed') and native.get('state')=='checked' and native.get('trace_allocation_tracking') and native.get('trace_replays')==33
        assert [v['case'] for v in native['cases']]==list(range(33))
        sources={**native['sources_sha256'],**{str(folder/k):v for k,v in native['outputs_sha256'].items()}}
        assert closed(sources)
        gather=read_json(folder/'gather-v2-audit.json',{});assert gather.get('passed') and closed(gather['sources_sha256'])
        sources.update(gather['sources_sha256'])
        schema=read_json(DATA/'decplm/runtime/schema.json');full=DATA/'decplm/mujoco-adaptive/allrows-solver-v2'
        with np.load(folder/'metadata.npz') as a:margin=a['includemargin'].copy()
        for i in range(33):
            input_path=full/f'case-{i}-constraint-inputs.npz';expected_path=full/f'case-{i}-constraint-reference.npz'
            for p in (input_path,expected_path):sources[str(p)]=digest(p)
            with np.load(input_path) as a:ids=np.flatnonzero(a[str(schema['names']['contact.dist'])]<margin)
            assert len(ids)<=64
            rows=np.r_[np.arange(36),36+(ids[:,None]*3+np.arange(3)).ravel()]
            errors={}
            with np.load(folder/f'pipeline-native-{i}.npz') as actual,np.load(expected_path) as expected:
                np.testing.assert_array_equal(actual['mapping'],np.pad(ids,(0,64-len(ids))))
                np.testing.assert_array_equal(actual['status'],[0,len(ids),0,0,0,0,0,0])
                for k in ('efc_J','efc_D','efc_aref'):
                    value=actual[k];want=np.zeros_like(value);want[:len(rows)]=expected[k][rows]
                    np.testing.assert_allclose(value,want,rtol=1e-4,atol=1e-4);errors[k]=float(abs(value-want).max())
            report['cases'].append(dict(case=i,passed=True,errors=errors))
        sources.update({str(p):digest(p) for p in (Path(__file__),folder/'pipeline-native.json',folder/'gather-v2-audit.json')})
        report.update(passed=True,sources_sha256=sources,trace_replays=33)
    except BaseException as error:
        report['error']=f'{type(error).__name__}: {error}';raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('CONTACT_GATHER_PIPELINE_AUDIT_PASS',len(report['cases']),flush=True)


if __name__=='__main__':audit()
