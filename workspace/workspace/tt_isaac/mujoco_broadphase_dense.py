"""Replace constant indexed broadphase gathers with FP32 one-hot matmuls.

Same full pair list, bounds, margin, plane equations and group membership.
All comparisons remain diagnostics; no CPU result enters native dispatch.
"""
import argparse
import fcntl
import os
from pathlib import Path
import site
import sys
import time

import numpy as np

from .storage import DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest


def directory():return DATA/'decplm/mujoco-broadphase/dense-v1'


def inputs():
    root=DATA/'decplm'
    files=[Path(__file__),Path(__file__).with_name('decplm_replay_probe.py'),
        Path(__file__).with_name('decplm_broadphase.py'),Path(__file__).with_name('jax_linalg.py'),
        root/'scene-mjx.mjb',root/'runtime/schema.json',root/'runtime/initial.npz',root/'initial.npz']
    return {str(p):digest(p) for p in files}


def function_for(model,groups,pairs,margin):
    import jax.numpy as jnp
    bounds=np.array(model.geom_aabb,dtype='float32');plane=np.asarray(model.geom_type)==0;bounds[plane]=0
    first,second=pairs.T
    left=np.eye(model.ngeom,dtype='float32')[first]
    right=np.eye(model.ngeom,dtype='float32')[second]
    membership=np.zeros((len(groups),len(pairs)),dtype='float32');offset=0
    for i,g in enumerate(groups):
        membership[i,offset:offset+g['pair_count']]=1;offset+=g['pair_count']
    def broadphase(position,rotation):
        # Slice each complete axis as a 2D column; static selection matrices
        # avoid pair_count x geom_count x axis broadcast/reduction temporaries.
        r=rotation.reshape(model.ngeom,9)
        centers=[];extents=[]
        for axis in range(3):
            terms=[r[:,axis*3+k:axis*3+k+1] for k in range(3)]
            center=position[:,axis:axis+1]+(terms[0]*jnp.asarray(bounds[:,0:1])+
                terms[1]*jnp.asarray(bounds[:,1:2])+terms[2]*jnp.asarray(bounds[:,2:3]))
            extent=(jnp.abs(terms[0])*jnp.asarray(bounds[:,3:4])+
                jnp.abs(terms[1])*jnp.asarray(bounds[:,4:5])+jnp.abs(terms[2])*jnp.asarray(bounds[:,5:6]))
            centers.append(center);extents.append(extent)
        features=jnp.concatenate([*centers,*extents,position,r[:,2:3],r[:,5:6],r[:,8:9]],axis=1)
        a=jnp.asarray(left)@features;b=jnp.asarray(right)@features
        gaps=jnp.abs(a[:,:3]-b[:,:3])-a[:,3:6]-b[:,3:6]
        box=(gaps[:,0:1]<=margin)&(gaps[:,1:2]<=margin)&(gaps[:,2:3]<=margin)
        delta=b[:,:3]-a[:,6:9];normal=a[:,9:12]
        distance=delta[:,0:1]*normal[:,0:1]+delta[:,1:2]*normal[:,1:2]+delta[:,2:3]*normal[:,2:3]
        radius=b[:,3:4]*jnp.abs(normal[:,0:1])+b[:,4:5]*jnp.abs(normal[:,1:2])+b[:,5:6]*jnp.abs(normal[:,2:3])
        possible=jnp.where(jnp.asarray(plane[first,None]),distance-radius<=margin,box)
        active=jnp.asarray(membership)@possible.astype(jnp.float32)>0
        return possible.astype(jnp.uint32).reshape(-1),active.astype(jnp.uint32).reshape(-1)
    return broadphase


def model_function():
    import mujoco
    from .decplm_replay_probe import BroadphaseOracle
    root=DATA/'decplm';oracle=BroadphaseOracle(root);schema=read_json(root/'runtime/schema.json')
    model=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
    pairs=np.stack((oracle.first,oracle.second),axis=1)
    if len(pairs)!=2402 or len(schema['groups'])!=185:raise ValueError('Require complete original broadphase')
    return model,oracle,function_for(model,schema['groups'],pairs,schema['margin'])


def checked_reference():
    d=directory();r=read_json(d/'reference.json',{})
    if not r.get('passed') or r.get('inputs_sha256')!=inputs():raise ValueError('Missing/current CPU broadphase proof required')
    if len(r.get('cases',[]))<64 or r.get('pairs')!=2402 or r.get('groups')!=185:
        raise ValueError('Incomplete original pair/group coverage')
    if ({v.get('case') for v in r['cases']}!=set(range(len(r['cases'])))
            or not all(v.get('passed') for v in r['cases'])):
        raise ValueError('Missing, duplicate or failed CPU broadphase cases')
    for case in r['cases']:
        p=d/f"case-{case['case']}.npz"
        if not p.is_file() or digest(p)!=case['sha256']:raise ValueError('Broadphase CPU fixture changed')
    return r


def prepare(export=False):
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu' if export else 'cpu')
    d=directory();d.mkdir(parents=True,exist_ok=True)
    if export:
        checked_reference()
        if (d/'export.json').exists():raise FileExistsError('Preserve prior export')
        temporary=d/f'tmp-{os.getpid()}';temporary.mkdir();os.environ['TMPDIR']=str(temporary)
        site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    import jax
    model,oracle,function=model_function()
    if export:
        with device_lock_path().open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            # JAX discovers/registers plugins lazily on its first backend query.
            # Match the existing adapter's initialization before TT lowerings.
            jax.devices('cpu')
            from tt_jax import codegen_py
            from .jax_linalg import install_tt_lowerings
            install_tt_lowerings()
            x=np.load(d/'case-0.npz')
            codegen_py(function,*[jax.device_put(x[k],jax.devices('tt')[0]) for k in ('position','rotation')],
                compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},export_path=str(d/'codegen'))
            graph=d/'codegen/graph_0/main.py'
            write_json(d/'export.json',dict(state='exported',passed=False,reference_sha256=digest(d/'reference.json'),
                inputs_sha256=inputs(),graph_sha256=digest(graph),task_success=False,checked_at=now()))
        return
    if (d/'reference.json').exists():raise FileExistsError('Preserve prior CPU reference')
    import mujoco
    from .decplm_broadphase import function_for as original_function
    schema=read_json(DATA/'decplm/runtime/schema.json');pairs=np.stack((oracle.first,oracle.second),axis=1)
    original,_=original_function(model,schema['groups'],pairs)
    cpu=jax.devices('cpu')[0]
    compiled=jax.jit(function,backend='cpu');baseline=jax.jit(original,backend='cpu')
    report=dict(state='running',passed=False,inputs_sha256=inputs(),pairs=2402,groups=185,cases=[],
        envelope_m=schema['margin'],task_success=False,speedup_verified=False)
    poses=[]
    for p in sorted((DATA/'decplm/broadphase').glob('case-*.npz')):
        with np.load(p) as a:poses.append((a['position'],a['rotation'],str(p)))
    data=mujoco.MjData(model)
    with np.load(DATA/'decplm/initial.npz') as a:
        for k in ('qpos','qvel','ctrl'):getattr(data,k)[:]=a[k]
    initial=data.qpos.copy();rng=np.random.default_rng(104729)
    for i in range(32):
        mujoco.mj_forward(model,data)
        poses.append((data.geom_xpos.astype('float32').copy(),data.geom_xmat.reshape(-1,3,3).astype('float32').copy(),'CPU original scene step '+str(i)))
        mujoco.mj_step(model,data)
    for i in range(32):
        data.qpos[:]=initial
        mujoco.mj_integratePos(model,data.qpos,rng.normal(size=model.nv),.08)
        mujoco.mj_forward(model,data)
        poses.append((data.geom_xpos.astype('float32').copy(),data.geom_xmat.reshape(-1,3,3).astype('float32').copy(),'seeded full-model configuration '+str(i)))
    for run in ('policy-d1a8218a13c84448','policy-tgs-c68af4b4841248a9'):
        p=DATA/'decplm/rollouts'/run/'error-state.npz'
        if not p.is_file():continue
        with np.load(p) as a:
            if 'geom_xpos' in a and 'geom_xmat' in a:poses.append((a['geom_xpos'].copy(),a['geom_xmat'].copy(),str(p)))
    with jax.default_device(cpu):
        for i,(position,rotation,source) in enumerate(poses):
            expected=oracle.evaluate(position,rotation)
            actual=[np.asarray(x) for x in compiled(position,rotation)]
            old=[np.asarray(x) for x in baseline(position,rotation)]
            file=d/f'case-{i}.npz'
            np.savez(file,position=position,rotation=rotation,pairs=expected[0].astype('uint32'),groups=expected[1].astype('uint32'),
                actual_pairs=actual[0],actual_groups=actual[1])
            case=dict(case=i,source=source,sha256=digest(file),passed=False);report['cases'].append(case)
            write_json(d/'reference.json',report)
            for a,b,c in zip(actual,expected,old):np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(a,c)
            case['passed']=True
    report.update(state='checked',passed=True,checked_at=now());write_json(d/'reference.json',report)
    print('DENSE_BROADPHASE_CPU',len(poses),'cases, all2402 pairs/all185 groups exact',flush=True)


def run():
    r=checked_reference();d=directory();e=read_json(d/'export.json',{});graph=d/'codegen/graph_0/main.py'
    if (e.get('inputs_sha256')!=inputs() or e.get('reference_sha256')!=digest(d/'reference.json')
            or not graph.is_file() or e.get('graph_sha256')!=digest(graph)):
        raise ValueError('Require current exact exported broadphase graph')
    path=d/'native.json'
    if path.exists():raise FileExistsError('Preserve previous native proof')
    os.environ['TT_VISIBLE_DEVICES']='0'
    import torch
    torch.set_num_threads(1)
    import ttnn
    from .decplm_world import Program
    from .generated_runtime import device_only
    report=dict(state='initializing',passed=False,pid=os.getpid(),inputs_sha256=inputs(),
        reference_sha256=digest(d/'reference.json'),export_sha256=digest(d/'export.json'),graph_sha256=digest(graph),
        cases=[],pairs=2402,groups=185,task_success=False,speedup_verified=False)
    device=None
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            sys.path.insert(0,str(graph.parent));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            program=Program(graph.parent,utils,retain_activations=True)
            for case in r['cases']:
                x=np.load(d/f"case-{case['case']}.npz")
                values=[ttnn.from_torch(torch.from_numpy(x[k]),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for k in ('position','rotation')]
                ttnn.synchronize_device(device);start=time.perf_counter()
                with device_only(utils):result=program(values)
                ttnn.synchronize_device(device);elapsed=time.perf_counter()-start
                actual=[ttnn.to_torch(v).numpy().copy() for v in result]
                output=d/f"actual-{case['case']}.npz";np.savez(output,pairs=actual[0],groups=actual[1])
                entry=dict(case=case['case'],passed=False,seconds=elapsed,file=output.name,sha256=digest(output))
                report['cases'].append(entry);write_json(path,report)
                for value,key in zip(actual,('pairs','groups')):np.testing.assert_array_equal(value,x[key])
                entry['passed']=True
            report.update(state='checked',passed=True,physics_cpu_fallback=False,isolated_numeric_proof_only=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    print('DENSE_BROADPHASE_NATIVE',len(report['cases']),'exact; not an integrated speedup',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['reference','export','run']);args=parser.parse_args()
    if args.mode=='run':run()
    else:prepare(args.mode=='export')
