"""Sixteen independent original-scene constraint systems in one batched graph."""
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def build():
    import jax
    from .mujoco_preconstraint_gather import build as single_build
    fn,*_=single_build()
    return jax.vmap(fn,in_axes=0)


def prepare():
    import jax
    folder=DATA/'decplm/mujoco-adaptive/batch16-constraints-v1';folder.mkdir(parents=True,exist_ok=True);path=folder/'reference.json'
    if path.exists():raise FileExistsError('Preserve batch constraint CPU proof')
    source=DATA/'decplm/mujoco-adaptive/preconstraint-gather-v1';r=read_json(source/'reference.json');a=read_json(DATA/'decplm/mujoco-adaptive/batch-contacts-v1/audit.json');assert r['passed'] and a['passed'] and closed(a['sources_sha256'])
    sources={**r['sources_sha256'],**r['inputs_sha256'],**{str(source/k):v for k,v in r['outputs_sha256'].items()}};assert closed(sources)
    for p in (Path(__file__),source/'reference.json',DATA/'decplm/mujoco-adaptive/batch-contacts-v1/audit.json'):sources[str(p)]=digest(p)
    report=dict(passed=False,batch_size=16,batches=[],sources_sha256=sources,native_verified=False,connected_physics_verified=False,speedup_verified=False,reference='Original single-environment constraint outputs; batch output is diagnostic only',rtol=1e-4,atol=1e-4)
    try:
        fn=jax.jit(build(),backend='cpu',compiler_options={'xla_disable_hlo_passes':'constant_folding'})
        for start in range(0,33,16):
            ids=[(start+e)%33 for e in range(16)];inputs=[];references=[]
            for i in ids:
                with np.load(source/f'case-{i}-inputs.npz') as a:inputs.append([a[str(n)].copy() for n in range(14)])
                with np.load(source/f'case-{i}-reference.npz') as a:references.append([a[k].copy() for k in ('efc_J','efc_D','efc_aref')])
            values=[np.stack([v[n] for v in inputs]) for n in range(14)];actual=[np.asarray(v) for v in fn(*values)];errors={};original=[]
            for n,k in enumerate(('efc_J','efc_D','efc_aref')):
                expected=np.stack([v[n] for v in references]);original.append(expected);np.testing.assert_allclose(actual[n],expected,rtol=1e-4,atol=1e-4);errors[k]=float(abs(actual[n]-expected).max())
            np.savez_compressed(folder/f'batch-{start}-inputs.npz',**{str(n):v for n,v in enumerate(values)})
            np.savez_compressed(folder/f'batch-{start}-reference.npz',**dict(zip(('efc_J','efc_D','efc_aref'),original,strict=True)),**{'batched_'+k:v for k,v in zip(('efc_J','efc_D','efc_aref'),actual,strict=True)})
            report['batches'].append(dict(start=start,cases=ids,passed=True,errors=errors));print('BATCH_CONSTRAINT_CPU',start,errors,flush=True)
        report.update(passed=True,outputs_sha256={p.name:digest(p) for p in folder.glob('*.npz')})
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';raise
    finally:write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':prepare()
