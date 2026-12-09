"""Independent original full-row acceleration/force check of packed Newton."""
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def audit():
    folder=DATA/'decplm/mujoco-adaptive/active-rows-v1';path=folder/'audit-newton-fixed.json'
    if path.exists():raise FileExistsError('Preserve independent fixed-slot Newton audit')
    n=read_json(folder/'native-newton-fixed.json',{});r=read_json(folder/'reference.json',{});p=read_json(folder/'audit-pack.json',{})
    full=DATA/'decplm/mujoco-adaptive/allrows-solver-v2';original=read_json(full/'reference.json')
    if (not n.get('passed') or n.get('state')!='checked' or not n.get('native_verified')
        or not n.get('trace_allocation_tracking') or not n.get('persistent_public_pack_slots')
        or not closed(n.get('sources_sha256')) or n.get('export_sha256')!=digest(folder/'export.json')
        or n.get('pack_sha256')!=digest(folder/'native-pack.json') or not p.get('passed')
        or p.get('native_sha256')!=digest(folder/'native-pack.json') or p.get('auditor_sha256')!=digest(ROOT/'tt_isaac/mujoco_active_rows_audit.py')
        or not closed(r.get('sources_sha256')) or not closed(r.get('inputs_sha256'))
        or not closed(original.get('sources_sha256'))
        or not closed({str(full/k):v for k,v in original.get('fixtures_sha256',{}).items()})
        or [x.get('case') for x in n.get('cases',[])]!=list(range(33))):
        raise ValueError('Complete current full-row references and native packed solve required')
    report=dict(state='running',passed=False,cases=[],native_sha256=digest(folder/'native-newton-fixed.json'),
        export_sha256=digest(folder/'export.json'),pack_audit_sha256=digest(folder/'audit-pack.json'),
        reference_sha256=digest(folder/'reference.json'),original_reference_sha256=digest(full/'reference.json'),
        auditor_sha256=digest(__file__),connected_physics_verified=False,speedup_verified=False,task_success=False)
    try:
        for row,spec in zip(n['cases'],original['cases'],strict=True):
            index=row['case']
            if not row.get('passed') or not closed({str(folder/row['file']):row.get('output_sha256')}):raise ValueError('Actual native Newton output changed')
            with np.load(folder/row['file']) as a:actual={k:a[k].copy() for k in a.files}
            with np.load(full/f'case-{index}-newton-inputs.npz') as a:jac,target=a['5'].copy(),a['7'].copy()
            ids=np.flatnonzero(np.any(jac[36:].reshape(12495,162)!=0,axis=1)|np.any(target[36:].reshape(12495,3)!=0,axis=1))
            if len(ids)>64:raise ValueError('Expected compact component references must fit')
            mapping=np.r_[np.arange(36),36+(ids[:,None]*3+np.arange(3)).ravel()]
            expected=np.zeros(37521,dtype='float32');expected[mapping]=actual['1'][:len(mapping)]
            np.testing.assert_array_equal(actual['expanded'],expected)
            if not all(np.isfinite(x).all() for x in actual.values()) or not bool(actual['3']):raise ValueError('Finite converged device outputs required')
            with np.load(full/f'case-{index}-newton-reference.npz') as a:
                error=float(abs(actual['0']-a['0']).max());force_error=float(abs(actual['expanded']-a['1']).max())
                np.testing.assert_allclose(actual['0'],a['0'],rtol=1e-4,atol=1e-2)
                np.testing.assert_allclose(actual['expanded'],a['1'],rtol=1e-4,atol=1e-2)
            bound=None
            if spec['max_c_qacc_error'] is not None:
                bound=(error+spec['max_c_qacc_error'])*.005
                if bound>=1e-3:raise AssertionError('Conservative independent original-C velocity budget failed')
            report['cases'].append(dict(case=index,passed=True,file=row['file'],output_sha256=row['output_sha256'],
                full_reference_acceleration_error=error,full_reference_force_error=force_error,
                conservative_original_c_velocity_error_bound=bound))
        report.update(state='checked',passed=True,independent_full_row_reference_verified=True,
            original_force_addresses_verified=True,trace_allocation_tracking_verified=True,
            maximum_acceleration_error=max(x['full_reference_acceleration_error'] for x in report['cases']))
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('ACTIVE_ROWS_NEWTON_AUDIT',len(report['cases']),flush=True);return report


if __name__=='__main__':audit()
