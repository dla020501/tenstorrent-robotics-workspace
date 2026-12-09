"""Conservative full-scene AABB gates, computed on NPU before narrow phases."""
import argparse
import fcntl
import importlib.util
import hashlib
import os
import site
import sys
import time
import traceback

import numpy as np
from .generated_runtime import initialize_constants,device_only,RUNTIME_AUDIT_VERSION
from .storage import DATA,now,read_json,write_json, device_lock_path

DIRECTORY=DATA/'decplm'/'broadphase'


def graph_directory(variant='default'):
    if variant not in ('default','flat2d'):raise ValueError('Unknown broadphase variant')
    return DIRECTORY if variant=='default' else DIRECTORY/variant


def metadata(model,state):
    """Static collision metadata for all candidate pairs, in driver order."""
    import jax
    import jax.numpy as jnp
    from mujoco.mjx._src import collision_driver as driver
    groups=driver._contact_groups(model,state);ordered=[];infos=[];pairs=[];offset=0
    for condim in sorted({key.condim for key in groups}):
        for number,(key,contact) in enumerate(groups.items()):
            if key.condim!=condim:continue
            pair=np.asarray(contact.geom,dtype='int32');pairs.extend(pair.tolist())
            repeat=driver._COLLISION_FUNC[key.types].ncon
            count=len(pair)*repeat
            infos.append({'id':f'g{number}','types':list(map(int,key.types)),'data_ids':list(map(int,key.data_ids)),
                          'pair_count':len(pair),'contact_start':offset,'contact_stop':offset+count,'slots_per_pair':repeat})
            offset+=count
            if repeat>1:contact=jax.tree_util.tree_map(lambda x:jnp.repeat(x,repeat,axis=0),contact)
            ordered.append(contact)
    contact=jax.tree_util.tree_map(lambda *x:jnp.concatenate(x),*ordered)
    contact=contact.replace(dist=jnp.ones(state.ncon,dtype=jnp.float32),pos=jnp.zeros((state.ncon,3)),
                            frame=jnp.broadcast_to(jnp.eye(3),(state.ncon,3,3)))
    return contact,infos,np.asarray(pairs,dtype='int32')


def function_for(model,groups,pairs):
    import jax.numpy as jnp
    bounds=np.array(model.geom_aabb,dtype='float32')
    plane=np.asarray(model.geom_type)==0;bounds[plane]=0
    membership=np.zeros((len(groups),len(pairs)),dtype='float32');offset=0
    for i,group in enumerate(groups):
        membership[i,offset:offset+group['pair_count']]=1;offset+=group['pair_count']
    # This extra envelope exceeds observed FP32 pose/bound roundoff. False
    # positives run the narrow phase; no active candidate may be discarded.
    margin=float(max(np.max(model.geom_margin)*2,np.max(model.pair_margin,initial=0)))+2e-4
    def broadphase(position,rotation):
        # Explicit three-axis operations avoid padding/reducing short boolean
        # vectors in the installed TT runtime. Preserve the same AABB and
        # conservative envelope; every original pair remains in the gate.
        def rotate_bound(value,local):
            return (value[:,:,0]*local[:,0,None]+value[:,:,1]*local[:,1,None]
                    +value[:,:,2]*local[:,2,None])
        def dot3(first,second):
            return first[:,0]*second[:,0]+first[:,1]*second[:,1]+first[:,2]*second[:,2]
        center=position+rotate_bound(rotation,jnp.asarray(bounds[:,:3]))
        extent=rotate_bound(jnp.abs(rotation),jnp.asarray(bounds[:,3:]))
        first,second=pairs.T
        gap=jnp.abs(center[first]-center[second])-extent[first]-extent[second]
        box=(gap[:,0]<=margin)&(gap[:,1]<=margin)&(gap[:,2]<=margin)
        normal=rotation[first,:,2]
        distance=dot3(center[second]-position[first],normal)
        radius=dot3(extent[second],jnp.abs(normal))
        possible=jnp.where(jnp.asarray(plane[first]),distance-radius<=margin,box)
        active=jnp.asarray(membership)@possible.astype(jnp.float32)>0
        return possible.astype(jnp.uint32),active.astype(jnp.uint32)
    return broadphase,margin


def prepare(export=False,variant='default',recorded_runs=()):
    directory=graph_directory(variant)
    directory.mkdir(parents=True,exist_ok=True)
    os.environ['TT_VISIBLE_DEVICES']='0';os.environ['JAX_PLATFORMS']='tt,cpu' if export else 'cpu'
    lock=None
    if export:
        tmp=directory/f'tmp-{os.getpid()}';tmp.mkdir(exist_ok=True);os.environ['TMPDIR']=str(tmp)
        site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
        lock=device_lock_path().open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    import jax
    import jax.numpy as jnp
    import mujoco
    from mujoco import mjx
    cpu=jax.devices('cpu')[0]
    if export:
        from .jax_linalg import install_tt_lowerings
        install_tt_lowerings()
    m=mujoco.MjModel.from_binary_path(str(DATA/'decplm'/'scene-mjx.mjb'))
    with jax.default_device(cpu):
        model=mjx.put_model(m);state=mjx.make_data(m)
        initial=np.load(DATA/'decplm'/'initial.npz')
        state=state.replace(**{k:jnp.asarray(initial[k],dtype=jnp.float32) for k in ('qpos','qvel','ctrl')})
        contact,groups,pairs=metadata(model,state);state=state.replace(contact=contact)
    function,margin=function_for(m,groups,pairs)
    if export:
        from tt_jax import codegen_py
        x=np.load(directory/'case-0.npz')
        codegen_py(function,*[jax.device_put(x[k],jax.devices('tt')[0]) for k in ('position','rotation')],
                   compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},export_path=str(directory/'codegen'))
        graph=directory/'codegen/graph_0/main.py'
        write_json(directory/'export.json',{'variant':variant,'graph_sha256':hashlib.sha256(graph.read_bytes()).hexdigest(),
                   'model_sha256':hashlib.sha256((DATA/'decplm/scene-mjx.mjb').read_bytes()).hexdigest(),
                   'legacy_rank3_membership_shape_present':f'[{len(groups)}, {len(pairs)}, 1]' in graph.read_text(),
                   'checked_at':now(),'passed':False,'task_success':False,'state':'exported'})
    else:
        runtime=DATA/'decplm'/'runtime';runtime.mkdir(exist_ok=True)
        leaves,_=jax.tree_util.tree_flatten(state)
        names={'.'.join(p.name for p in path):i for i,(path,x) in enumerate(jax.tree_util.tree_flatten_with_path(state)[0])}
        schema={'names':names,'groups':groups,'leaf_count':len(leaves),
                'shapes':{str(i):list(x.shape) for i,x in enumerate(leaves)},'all_pair_count':len(pairs),'margin':margin}
        if variant=='default':
            np.savez(runtime/'initial.npz',**{str(i):np.asarray(x) for i,x in enumerate(leaves) if x.size})
            write_json(runtime/'schema.json',schema)
        elif read_json(runtime/'schema.json')!=schema:
            raise ValueError('Broadphase variant must preserve the integrated schema exactly')
        compiled=jax.jit(function,backend='cpu');pair_map={tuple(sorted(pair)):i for i,pair in enumerate(pairs)}
        d=mujoco.MjData(m)
        for key in ('qpos','qvel','ctrl'):getattr(d,key)[:]=initial[key]
        cases=[]
        for case,steps in enumerate((0,8,64)):
            while d.time+1e-8<steps*m.opt.timestep:mujoco.mj_step(m,d)
            mujoco.mj_forward(m,d)
            position=d.geom_xpos.astype('float32');rotation=d.geom_xmat.reshape(-1,3,3).astype('float32')
            possible,active=[np.asarray(x) for x in compiled(position,rotation)]
            for c in d.contact:
                index=pair_map[tuple(sorted((int(c.geom1),int(c.geom2))))]
                assert possible[index],f'Broadphase incorrectly discarded C contact {c.geom}'
            np.savez(directory/f'case-{case}.npz',position=position,rotation=rotation,pairs=possible,groups=active)
            cases.append({'case':case,'c_contacts':int(d.ncon),'active_pairs':int(possible.sum()),
                          'active_groups':[g['id'] for g,a in zip(groups,active) if a]})
            print('CASE',cases[-1],flush=True)
        for run_id in recorded_runs:
            import re
            if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',run_id):raise ValueError('Invalid recorded run')
            path=DATA/'decplm/rollouts'/run_id/'error-state.npz';saved=np.load(path,allow_pickle=False)
            position=saved['geom_xpos'];rotation=saved['geom_xmat']
            if position.shape!=(m.ngeom,3) or rotation.shape!=(m.ngeom,3,3):raise ValueError('Recorded geometry shape changed')
            if not np.isfinite(position).all() or not np.isfinite(rotation).all():raise ValueError('Nonfinite recorded geometry')
            possible,active=[np.asarray(x) for x in compiled(position,rotation)]
            from .decplm_replay_probe import expected_flags
            independent=expected_flags(DATA/'decplm',position,rotation)
            for a,e in zip((possible,active),independent):np.testing.assert_array_equal(a,e)
            case=len(cases)
            np.savez(directory/f'case-{case}.npz',position=position,rotation=rotation,pairs=possible,groups=active)
            cases.append({'case':case,'source_run':run_id,'state_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                          'active_pairs':int(possible.sum()),'active_groups':[g['id'] for g,a in zip(groups,active) if a],
                          'scope':'Actual saved NPU geometry vs independent AABBs, no CPU task stepping'})
            print('RECORDED_CASE',cases[-1],flush=True)
        write_json(directory/'reference.json',{'passed':True,'task_success':False,'cases':cases,'variant':variant,
                   'all_pairs':len(pairs),'all_groups':len(groups),'extra_envelope_m':margin,'checked_at':now()})
    if lock:lock.close()


def run(variant='default',repeats=1):
    os.environ['TT_VISIBLE_DEVICES']='0'
    import torch
    torch.set_num_threads(1)
    import ttnn
    directory=graph_directory(variant)
    graph=directory/'codegen'/'graph_0';sys.path.insert(0,str(graph));import utils
    spec=importlib.util.spec_from_file_location('decplm_broadphase_generated',graph/'main.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    reference=read_json(directory/'reference.json')
    report={**reference,'component':'broadphase','runtime':'0.79.0','passed':False,'state':'running','cases':[],'variant':variant}
    report.update(graph_sha256=hashlib.sha256((graph/'main.py').read_bytes()).hexdigest(),
                  runtime_audit_version=RUNTIME_AUDIT_VERSION,formulation='explicit-three-axis-aabb',
                  retained_activations=True,
                  model_sha256=hashlib.sha256((DATA/'decplm/scene-mjx.mjb').read_bytes()).hexdigest())
    path=DATA/'decplm'/'component-broadphase-metal.json' if variant=='default' else directory/'native.json'
    write_json(path,report)
    device=None;started=time.perf_counter()
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            initialize_constants(module,utils)
            module.ttnn.retain_activations=True
            for iteration in range(repeats*len(reference['cases'])):
                case=reference['cases'][iteration%len(reference['cases'])]['case']
                x=np.load(directory/f'case-{case}.npz')
                inputs=[ttnn.from_torch(torch.from_numpy(x[k]),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for k in ('position','rotation')]
                with device_only(utils):outputs=module._main(inputs)
                actual=[ttnn.to_torch(y).numpy() for y in outputs]
                for a,k in zip(actual,('pairs','groups')):np.testing.assert_array_equal(a,x[k])
                report['cases'].append({'case':case,'repeat':iteration//len(reference['cases']),'passed':True,'active_pairs':int(actual[0].sum()),'active_groups':int(actual[1].sum()),
                       'dynamic_cpu_readback_blocked':True,'outputs_on_device':all(ttnn.is_tensor_storage_on_device(y) for y in outputs)})
                print('CASE',report['cases'][-1],flush=True)
            report.update(state='passed',passed=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');traceback.print_exc();raise
        finally:
            report.update(wall_seconds=time.perf_counter()-started,checked_at=now());write_json(path,report)
            if device is not None:ttnn.close_mesh_device(device)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['reference','export','run'])
    parser.add_argument('--variant',choices=['default','flat2d'],default='default')
    parser.add_argument('--recorded-run',action='append',default=[])
    parser.add_argument('--repeats',type=int,default=1);args=parser.parse_args()
    if args.repeats<1:parser.error('repeats must be positive')
    if args.mode=='run':run(args.variant,args.repeats)
    else:prepare(args.mode=='export',args.variant,args.recorded_run)
