"""Independent NumPy audit of every actual row and force address on chip0."""
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def audit_pack():
    folder=DATA/'decplm/mujoco-adaptive/active-rows-v1';path=folder/'audit-pack.json'
    if path.exists():raise FileExistsError('Preserve independent actual row audit')
    c,d,n=(read_json(folder/name,{}) for name in ('reference.json','device-contract.json','native-pack.json'))
    if (not c.get('passed') or not closed(c.get('sources_sha256')) or not closed(c.get('inputs_sha256'))
        or not d.get('passed') or not closed(d.get('sources_sha256')) or not n.get('passed') or n.get('state')!='checked'
        or not closed(n.get('sources_sha256')) or n.get('reference_sha256')!=digest(folder/'reference.json')
        or n.get('device_contract_sha256')!=digest(folder/'device-contract.json')
        or [r.get('case') for r in n.get('cases',[])]!=list(range(37))):raise ValueError('Complete actual packing proof required')
    report=dict(state='running',passed=False,cases=[],native_sha256=digest(folder/'native-pack.json'),
        reference_sha256=digest(folder/'reference.json'),auditor_sha256=digest(__file__),
        connected_physics_verified=False,speedup_verified=False,task_success=False)
    try:
        for row in n['cases']:
            index=row['case'];full=DATA/'decplm/mujoco-adaptive/allrows-solver-v2'/f'case-{index if index<33 else 0}-newton-inputs.npz'
            with np.load(full) as a:friction,jac,weight,target=[a[str(i)].copy() for i in (4,5,6,7)]
            if index>=33:
                jac[36:]=0.;target[36:]=0.
                if index==34:jac[36+np.arange(65)*3,0]=1.
                if index==35:jac[36,0]=np.array([1],dtype='uint32').view('float32')[0];target[39]=-0.
                if index==36:weight[126]=np.nan
            ids=np.flatnonzero(np.any(jac[36:].reshape(12495,162)!=0,axis=1)|np.any(target[36:].reshape(12495,3)!=0,axis=1))
            fallback=len(ids)>64 or not all(np.isfinite(x).all() for x in (friction,jac,weight,target))
            if not row.get('passed') or not closed({str(folder/row['file']):row.get('output_sha256')}):raise ValueError('Actual packing output changed')
            with np.load(folder/row['file']) as a:actual={k:a[k].copy() for k in a.files}
            np.testing.assert_array_equal(actual['status'],np.r_[int(fallback),len(ids),int(index==36),np.zeros(5,dtype='uint32')])
            np.testing.assert_array_equal(actual['mapping'],np.r_[ids[:64],np.full(64-min(64,len(ids)),-1)])
            if fallback:assert np.isnan(actual['expanded']).all()
            else:
                mapping=np.r_[np.arange(36),36+(ids[:,None]*3+np.arange(3)).ravel()]
                missing=np.setdiff1d(np.arange(37521),mapping)
                np.testing.assert_array_equal(jac[missing],0.);np.testing.assert_array_equal(target[missing],0.)
                for name,original in [('jac',jac),('weight',weight),('target',target)]:
                    np.testing.assert_array_equal(actual[name][:len(mapping)],original[mapping]);np.testing.assert_array_equal(actual[name][len(mapping):],0.)
                np.testing.assert_array_equal(actual['friction'][:len(ids)],friction[ids]);np.testing.assert_array_equal(actual['friction'][len(ids):],1.)
                sentinel=np.zeros(37521,dtype='float32');sentinel[mapping]=np.arange(len(mapping),dtype='float32')+1
                np.testing.assert_array_equal(actual['expanded'],sentinel)
            report['cases'].append(dict(case=index,passed=True,file=row['file'],output_sha256=row['output_sha256'],contacts=len(ids),fallback=fallback))
        report.update(state='checked',passed=True,independent_numpy_verified=True,all_original_row_addresses_preserved=True,
            overflow_and_nonfinite_fallback_verified=True,smallest_float32_nonzero_preserved=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('ACTIVE_ROWS_PACK_AUDIT',len(report['cases']),flush=True);return report


if __name__=='__main__':audit_pack()
