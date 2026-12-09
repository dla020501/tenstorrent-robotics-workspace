"""Isolated full-vertex g31 collision reference/export/native validation.

No old collision graph/model/profile evidence is rewritten. CPU MuJoCo queries
are independent fixture checks; runtime collision arithmetic is device-only.
"""
import argparse
import fcntl
import os
from pathlib import Path
import site
import sys

import numpy as np

from .storage import DATA,ROOT,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest


def directory():return DATA/'decplm/mujoco-adaptive/g31-v1'


def sources():
    from mujoco.mjx._src import collision_convex,collision_driver,math
    files=[Path(__file__),ROOT/'tt_isaac/convex_geometry.py',ROOT/'tt_isaac/jax_manifold.py',
        ROOT/'tt_isaac/jax_mjx_compat.py',ROOT/'tt_isaac/jax_linalg.py',ROOT/'tt_isaac/jax_compact_edge_selection.py',
        ROOT/'tt_isaac/decplm_world.py',ROOT/'tt_isaac/generated_runtime.py',
        Path(collision_convex.__file__),Path(collision_driver.__file__),Path(math.__file__),
        DATA/'decplm/scene-mjx.mjb',DATA/'decplm/runtime/schema.json',DATA/'decplm/runtime/initial.npz']
    return {str(p):digest(p) for p in files}


def build():
    import jax
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import collision_driver as driver
    from .convex_geometry import rebuild_convex_geometry
    from .jax_manifold import unique_contacts
    m=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
    model,audit=rebuild_convex_geometry(mjx.put_model(m));template=mjx.make_data(m)
    key,raw_pairs=list(driver._geom_groups(model).items())[31]
    pairs=np.asarray(raw_pairs,dtype='int32')[:,:2]
    if tuple(key.types)!=(2,7) or tuple(key.data_ids)!=(-1,16) or len(pairs)!=72:
        raise ValueError('Preserve original72 g31 mesh pairs')
    def function(position,rotation):
        result=driver._COLLISION_FUNC[key.types](model,template.replace(geom_xpos=position,geom_xmat=rotation),key,pairs)
        return unique_contacts(*result,slots_per_pair=1)
    return function,m,model,key,pairs,audit


def prepare():
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import mujoco
    folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'reference.json').exists():raise FileExistsError('Preserve g31 reference')
    function,m,model,key,pairs,audit=build();compiled=jax.jit(function,backend='cpu')
    positions=[];recorded={};kinds=[]
    root=DATA/'decplm'
    for i in range(3):
        p=root/f'mujoco-adaptive/g29-v1/input-{i}.npz';recorded[str(p)]=digest(p)
        with np.load(p) as a:positions.append((a['position'].copy(),a['rotation'].copy()))
        kinds.append(dict(kind='original-native-kinematics-fixture',fixture=i))
    actual=root/'mujoco-adaptive/cbox-cplane-connected-v1/own-state-046.npz';recorded[str(actual)]=digest(actual)
    d=mujoco.MjData(m)
    with np.load(actual) as a:d.qpos[:]=a['qpos'];d.qvel[:]=a['qvel']
    mujoco.mj_forward(m,d)
    positions.append((d.geom_xpos.astype('float32'),d.geom_xmat.reshape(-1,3,3).astype('float32')))
    kinds.append(dict(kind='CPU-FK-at-actual-native47-step-state'))
    first,second=pairs[0];radius=float(m.geom_size[first,0]);ca=np.array([[-radius,0,0],[radius,0,0]],dtype='float32');cb=np.asarray(model.mesh_convex[16].vert)
    center_a,center_b=ca.mean(0),cb.mean(0)
    for gap in (-.01,-.001,-1e-5,0.,1e-5,.01):
        p,r=[v.copy() for v in positions[-1]];r[first]=np.eye(3);r[second]=np.eye(3)
        p[first]=[0,0,0];p[second]=center_a-center_b
        p[second,0]=float(ca[:,0].max()-cb[:,0].min()+gap)
        positions.append((p,r));kinds.append(dict(kind='face-support-boundary',gap=gap))
    p,r=[v.copy() for v in positions[3]];p[first]=0;p[second]=center_a-center_b;r[first]=r[second]=np.eye(3)
    positions.append((p,r));kinds.append(dict(kind='deep-centroid-overlap'))
    report=dict(state='running',passed=False,sources_sha256=sources(),recorded_sources_sha256=recorded,
        pairs=72,contact_slots=72,cases=[],geometry_audit=audit,task_success=False,
        scope='Current full-vertex hulls and original SAT/cleanup on all72 original mesh pairs; no connected/task credit')
    try:
        for i,((position,rotation),kind) in enumerate(zip(positions,kinds)):
            inputs=folder/f'input-{i}.npz';np.savez(inputs,position=position,rotation=rotation)
            print('G31_CPU_BEGIN',i,kind,flush=True)
            outputs=[np.asarray(x) for x in compiled(position,rotation)]
            if not all(np.isfinite(x).all() for x in outputs):raise FloatingPointError('Nonfinite CPU g31 manifold')
            query=mujoco.MjData(m);query.geom_xpos[:]=position;query.geom_xmat[:]=rotation.reshape(-1,9)
            c_distance=float(mujoco.mj_geomDistance(m,query,int(first),int(second),10.,None))
            active=int((outputs[0][:1]<0).sum())
            if c_distance < -1e-5 and not active:raise AssertionError('SAT misses independently confirmed C overlap')
            if c_distance > 1e-5 and active:raise AssertionError('SAT invents contact for independently separated C hulls')
            file=folder/f'reference-{i}.npz';np.savez(file,**{str(n):x for n,x in enumerate(outputs)})
            row=dict(case=i,**kind,c_distance=c_distance,first_pair_active_contacts=active,
                all_active_contacts=int((outputs[0]<0).sum()),passed=True,input_file=inputs.name,input_sha256=digest(inputs),
                output_file=file.name,output_sha256=digest(file))
            report['cases'].append(row);print('G31_CPU',row,flush=True)
        np.savez(folder/'geometry.npz',pairs=pairs,**{f'{name}_{i}':np.asarray(getattr(model.mesh_convex[i],name))
            for i in key.data_ids if i>=0 for name in ('vert','face','face_normal','edge','edge_face_normal')})
        report.update(state='checked',passed=True,geometry_sha256=digest(folder/'geometry.npz'))
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(folder/'reference.json',{**report,'checked_at':now()})
    return report


def checked_reference():
    folder=directory();r=read_json(folder/'reference.json',{})
    if not r.get('passed') or r.get('sources_sha256')!=sources() or len(r.get('cases',[]))!=11:
        raise ValueError('Require complete current all-pair g31 reference')
    for p,sha in r['recorded_sources_sha256'].items():
        if not Path(p).is_file() or digest(p)!=sha:raise ValueError('Actual g31 reference source changed')
    for row in r['cases']:
        for name,key in [('input_file','input_sha256'),('output_file','output_sha256')]:
            if Path(row[name]).name!=row[name] or digest(folder/row[name])!=row[key]:raise ValueError('g31 fixture changed')
    if digest(folder/'geometry.npz')!=r['geometry_sha256']:raise ValueError('g31 vertices/topology changed')
    return r


def export():
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu')
    folder=directory()
    if (folder/'export.json').exists():raise FileExistsError('Preserve g31 native export')
    temporary=folder/f'tmp-{os.getpid()}';temporary.mkdir(exist_ok=True);os.environ['TMPDIR']=str(temporary)
    site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        import jax
        cpu=jax.devices('cpu')[0];reference=checked_reference()
        from .jax_linalg import install_tt_lowerings
        from .jax_mjx_compat import install
        from .jax_compact_edge_selection import install as install_compact_edges
        install_tt_lowerings();install();install_compact_edges()
        with jax.default_device(cpu):function,*_=build()
        compiled=jax.jit(function,backend='cpu')
        for row in reference['cases']:
            with np.load(folder/row['input_file']) as a:values=[jax.device_put(a[n],cpu) for n in ('position','rotation')]
            actual=compiled(*values)
            with np.load(folder/row['output_file']) as a:
                for i,value in enumerate(actual):np.testing.assert_allclose(value,a[str(i)],rtol=1e-5,atol=3e-5)
        from tt_jax import codegen_py
        print('G31_EXPORT_BEGIN',flush=True)
        codegen_py(function,*[jax.device_put(x,jax.devices('tt')[0]) for x in values],
            compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},export_path=str(folder/'codegen'))
        e=dict(state='exported',passed=True,pid=os.getpid(),sources_sha256=sources(),reference_sha256=digest(folder/'reference.json'),
            graph_sha256=digest(folder/'codegen/graph_0/main.py'),all_rewritten_cpu_cases_verified=True,task_success=False,checked_at=now())
        write_json(folder/'export.json',e);return e


def checked_export():
    checked_reference();folder=directory();e=read_json(folder/'export.json',{})
    if not e.get('passed') or e.get('sources_sha256')!=sources() or e.get('reference_sha256')!=digest(folder/'reference.json') \
            or e.get('graph_sha256')!=digest(folder/'codegen/graph_0/main.py'):
        raise ValueError('Require current g31 native export')
    return e


def native():
    e=checked_export();r=checked_reference();folder=directory();path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve physical g31 validation')
    os.environ['TT_VISIBLE_DEVICES']='0';device=None
    report=dict(state='initializing',passed=False,pid=os.getpid(),cases=[],sources_sha256=sources(),
        export_sha256=digest(folder/'export.json'),graph_sha256=e['graph_sha256'],physics_cpu_fallback=False,task_success=False)
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn
            torch.set_num_threads(1)
            from .decplm_world import Program
            from .generated_runtime import device_only
            sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            program=Program(folder/'codegen/graph_0',utils,retain_activations=True)
            for row in r['cases']:
                with np.load(folder/row['input_file']) as a:values=[ttnn.from_torch(torch.from_numpy(a[n].copy()),dtype=ttnn.float32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for n in ('position','rotation')]
                print('G31_NATIVE_BEGIN',row['case'],flush=True)
                with device_only(utils):outputs=program(values)
                actual={str(i):ttnn.to_torch(value).numpy().copy() for i,value in enumerate(outputs)}
                file=folder/f"actual-{row['case']}.npz";np.savez(file,**actual)
                errors={}
                with np.load(folder/row['output_file']) as a:
                    for i in range(3):
                        key=str(i);errors[key]=float(abs(actual[key]-a[key]).max())
                        np.testing.assert_allclose(actual[key],a[key],rtol=1e-4,atol=3e-5)
                item=dict(case=row['case'],passed=True,errors=errors,file=file.name,sha256=digest(file))
                report['cases'].append(item);report['state']='running';write_json(path,report);print('G31_NATIVE',item,flush=True)
            report.update(state='checked',passed=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','export','native']);args=p.parse_args();{'prepare':prepare,'export':export,'native':native}[args.mode]()
