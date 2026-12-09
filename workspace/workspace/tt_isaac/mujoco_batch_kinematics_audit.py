"""Independent unmodified MuJoCo C replay of every actual batch FK output."""
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_batch_kinematics_native_v2 import directory,sources
from .mujoco_precision_kinematics import directory as source_directory,OUTPUTS


def audit():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned original MuJoCo C required')
    folder=directory();path=folder/'audit.json';n=read_json(folder/'native-v2.json',{});base=source_directory();c=read_json(base/'contract.json')
    if path.exists():raise FileExistsError('Preserve batch FK audit')
    expected_batches=[(b,start,[(start+i)%145 for i in range(b)]) for b in (4,16) for start in range(0,145,b)]
    if not n.get('passed') or n.get('sources_sha256')!=sources() or not closed(n['sources_sha256']) or [(r['batch_size'],r['start'],r['cases']) for r in n['batches']]!=expected_batches:
        raise ValueError('Complete current physical batch results required')
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
    report=dict(state='running',passed=False,sources_sha256={**sources(),str(folder/'native-v2.json'):digest(folder/'native-v2.json'),str(__file__):digest(__file__),str(DATA/'decplm/scene-mjx.mjb'):digest(DATA/'decplm/scene-mjx.mjb')},batches=[],complete_batched_physics_verified=False,cpu_speedup_verified=False)
    try:
        for row in n['batches']:
            file=folder/row['file']
            if not row['passed'] or digest(file)!=row['output_sha256']:raise ValueError('Native outputs changed')
            report['sources_sha256'][str(file)]=digest(file)
            with np.load(file) as a:actual={k:a[k].copy() for k in a.files}
            maximum=0.
            for env,i in enumerate(row['cases']):
                with np.load(base/c['cases'][i]['file']) as a:qp=a['qpos'].copy()
                np.testing.assert_array_equal(actual['input_qpos'][env],qp)
                # Input is separately named by the native recorder; normalized output
                # qpos can differ for nonunit quaternions, so replay original fixture.
                data=mujoco.MjData(model);data.qpos[:]=qp;mujoco.mj_kinematics(model,data)
                expected=np.concatenate([getattr(data,name).ravel() for name,_ in OUTPUTS])
                raw=actual['raw'][env]
                np.testing.assert_allclose(raw[:len(expected)],expected,rtol=1e-12,atol=1e-12)
                np.testing.assert_array_equal(raw[len(expected):],0.)
                maximum=max(maximum,float(abs(raw[:len(expected)]-expected).max()))
                for name,shape in OUTPUTS:
                    np.testing.assert_allclose(actual[name][env],getattr(data,name).reshape(shape).astype('float32'),rtol=1e-6,atol=2e-7)
            report['batches'].append(dict(**row,independent_c_verified=True,maximum_raw_error=maximum))
        report.update(state='checked',passed=True,environments=sum(r['batch_size'] for r in n['batches']),distinct_cases=145,batch_sizes=[4,16],independent_original_c_verified=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_KINEMATICS_AUDIT_PASS',report['environments'],flush=True)
    return report

if __name__=='__main__':audit()
