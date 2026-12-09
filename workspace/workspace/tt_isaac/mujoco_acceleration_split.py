"""Original full force assembly, followed by a separate triangular mass solve."""
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest


def build():
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import forward
    from .mjx_partition import DataStage
    m=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
    model=mjx.put_model(m);template=mjx.make_data(m)
    def force(model,data):return data.replace(qfrc_smooth=forward.fwd_acceleration(model,data).qfrc_smooth)
    stage=DataStage('smooth_force',model,template,force)
    return stage,model,template


def prepare():
    import jax
    from mujoco.mjx._src import forward,support,smooth
    folder=DATA/'decplm/mujoco-adaptive/acceleration-split-v1';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'reference.json'
    if path.exists():raise FileExistsError('Preserve split acceleration reference')
    stage,model,template=build();leaves,tree=jax.tree_util.tree_flatten(template)
    fields={name:i for i,value in enumerate(leaves) for name in template.__dataclass_fields__ if getattr(template,name) is value}
    assert stage.outputs==[fields['qfrc_smooth']]
    compiled=jax.jit(stage.function,backend='cpu')
    original=jax.jit(lambda d:forward.fwd_acceleration(model,d),backend='cpu')
    report=dict(passed=False,cases=[],stage=stage.info,qLD_leaf=fields['qLD'],qacc_leaf=fields['qacc_smooth'],sources_sha256={str(p):digest(p) for p in (Path(__file__),Path(forward.__file__),Path(support.__file__),Path(smooth.__file__),ROOT/'tt_isaac/mjx_partition.py',DATA/'decplm/scene-mjx.mjb')},native_verified=False,connected_physics_verified=False,speedup_verified=False)
    try:
        for case in range(3):
            source=DATA/'decplm/pipeline';source=source if case==0 else source/f'case{case}'
            values=list(leaves)
            for p in [source/'initial.npz',*[source/(name+'-reference.npz') for name in ('kinematics','com_pos','crb','factor_m','transmission','fwd_velocity','fwd_actuation')]]:
                report['sources_sha256'][str(p)]=digest(p)
                with np.load(p) as a:
                    for k in a.files:values[int(k)]=jax.numpy.asarray(a[k])
            state=jax.tree_util.tree_unflatten(tree,values)
            for variant in range(4):
                data=state
                if variant:
                    rng=np.random.default_rng(100*case+variant)
                    if variant in (1,3):data=data.replace(qfrc_applied=jax.numpy.asarray(rng.uniform(-1,1,54),dtype='float32'))
                    if variant in (2,3):data=data.replace(xfrc_applied=jax.numpy.asarray(rng.uniform(-1,1,(54,6)),dtype='float32'))
                live,_=jax.tree_util.tree_flatten(data);args=[np.asarray(live[i]) for i in stage.inputs]
                force=np.asarray(compiled(*args)[0]);expected=original(data)
                np.testing.assert_array_equal(force,np.asarray(expected.qfrc_smooth))
                upper=np.triu(np.asarray(data.qLD));assert upper.shape==(54,54)
                acc=np.linalg.solve(upper.astype(np.float64),np.linalg.solve(upper.astype(np.float64).T,force.astype(np.float64)))
                np.testing.assert_allclose(acc,np.asarray(expected.qacc_smooth),rtol=1e-4,atol=1e-4)
                i=len(report['cases']);np.savez_compressed(folder/f'case-{i}.npz',**{str(n):v for n,v in enumerate(args)},upper=upper,force=force,acceleration=acc,mjx_acceleration=np.asarray(expected.qacc_smooth))
                report['cases'].append(dict(case=i,source_case=case,applied_force_variant=variant,passed=True));print('SPLIT_ACCELERATION_CPU',i,flush=True)
        report.update(passed=True,outputs_sha256={p.name:digest(p) for p in folder.glob('case-*.npz')})
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';raise
    finally:write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':prepare()
