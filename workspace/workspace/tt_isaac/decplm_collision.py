"""Narrow-phase diagnostics on actual decPLM collision groups, without culling."""
import argparse
import fcntl
import importlib.util
import hashlib
import os
import re
import site
import sys
import time
import traceback
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

from .generated_runtime import device_only,initialize_constants
from .storage import DATA,now,read_json,write_json, device_lock_path

GROUPS={'plane-sphere':(0,2),'box-box':(6,6)}


def export(group,platform,recorded_run=None,recorded_controls=None,variant='default',recorded_probe=None,recorded_training=None,recorded_geometry=None,compact_edge_selection=False):
    if group not in GROUPS and not re.fullmatch(r'g\d+',group):raise ValueError('Unknown shape group')
    os.environ['TT_VISIBLE_DEVICES']='0';os.environ['JAX_PLATFORMS']='tt,cpu' if platform=='tt' else 'cpu'
    directory=DATA/'decplm'/'contacts'/group;directory.mkdir(parents=True,exist_ok=True)
    if variant not in ('default','flat2d'):raise ValueError('Unknown collision variant')
    if variant!='default':directory=directory/variant;directory.mkdir(parents=True,exist_ok=True)
    diagnostic_name=group+('-'+variant if variant!='default' else '')
    if platform=='tt':
        tmp=directory/f'tmp-{os.getpid()}';tmp.mkdir(exist_ok=True);os.environ['TMPDIR']=str(tmp)
        site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    lock=None
    if platform=='tt':
        lock=device_lock_path().open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    import jax
    import jax.numpy as jnp
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import collision_driver as driver
    cpu=jax.devices('cpu')[0]
    if platform=='tt':
        from .jax_linalg import install_tt_lowerings
        from .jax_mjx_compat import install
        install_tt_lowerings();install()
    if compact_edge_selection:
        from .jax_compact_edge_selection import install as install_compact_edges
        install_compact_edges()
    m=mujoco.MjModel.from_binary_path(str(DATA/'decplm'/'scene-mjx.mjb'))
    from .convex_geometry import rebuild_convex_geometry,POLICY
    with jax.default_device(cpu):
        model,audit=rebuild_convex_geometry(mjx.put_model(m));template=mjx.make_data(m)
    write_json(DATA/'decplm/convex-geometry-audit.json',{**audit,'checked_at':now()})
    groups=driver._geom_groups(model)
    entries=[]
    for number,(key,pairs) in enumerate(groups.items()):
        entries.append({'id':f'g{number}','types':list(map(int,key.types)),
                        'data_ids':list(map(int,key.data_ids)),'condim':int(key.condim),
                        'pairs':len(pairs),'contact_slots':len(pairs)*driver._COLLISION_FUNC[key.types].ncon})
    write_json(DATA/'decplm'/'collision-contract.json',{'groups':entries,'total_shape_groups':len(groups),
               'geometry_pairs':sum(g['pairs'] for g in entries),'contact_slots':sum(g['contact_slots'] for g in entries),
               'checked_at':now(),'task_success':False})
    if group in GROUPS:
        matched=[(key,pairs) for key,pairs in groups.items() if tuple(map(int,key.types))==GROUPS[group]]
        assert len(matched)==1
        key,pairs=matched[0]
    else:
        number=int(group[1:])
        if number>=len(groups):raise ValueError('Shape group index outside model contract')
        key,pairs=list(groups.items())[number]
    geom=jax.device_put(np.asarray(pairs,dtype=np.int32)[:,:2],cpu)
    collision=driver._COLLISION_FUNC[key.types]
    from .jax_manifold import unique_contacts,POLICY as MANIFOLD_POLICY
    cleanup=collision.ncon>1 and (7 in key.types or tuple(map(int,key.types))==(6,6))
    def function(position,rotation):
        result=collision(model,template.replace(geom_xpos=position,geom_xmat=rotation),key,geom)
        if cleanup:
            result=unique_contacts(*result,slots_per_pair=collision.ncon)
        return result
    report={'group':group,'variant':variant,'geometry_pairs':len(pairs),'contact_slots':len(pairs)*collision.ncon,
            'geometry_pairs_sha256':hashlib.sha256(np.asarray(pairs,dtype='int32')[:,:2].tobytes()).hexdigest(),
            'types':list(map(int,key.types)),'data_ids':list(map(int,key.data_ids)),
            'group_id':next(entry['id'] for entry in entries if entry['types']==list(map(int,key.types)) and entry['data_ids']==list(map(int,key.data_ids)) and entry['condim']==int(key.condim)),
            'total_model_groups':len(groups),'coverage':'Only this complete shape group; remaining shape groups and constraint solve are not verified',
            'manifold_policy':MANIFOLD_POLICY if cleanup else 'mjx-original',
            'convex_geometry_policy':POLICY if 7 in key.types else 'primitive',
            'task_success':False,'checked_at':now()}
    if compact_edge_selection:
        from .decplm_parameter_world import digest
        report['compact_edge_selection_sha256']=digest(os.path.join(os.path.dirname(__file__),'jax_compact_edge_selection.py'))
    if platform=='tt':
        from tt_jax import codegen_py
        initial=np.load(DATA/'decplm'/'component-kinematics-metal-case0.npz')
        inputs=[jax.device_put(initial[k],jax.devices('tt')[0]) for k in ('actual_2','actual_3')]
        print('EXPORT',report,flush=True)
        (directory/'graph.mlir').write_text(jax.jit(function,backend='tt').lower(*inputs).as_text())
        diagnostic=DATA/'decplm'/f'component-contact-{diagnostic_name}-export.json'
        write_json(diagnostic,{**report,'state':'compiling','passed':False,'platform':'tt'})
        try:
            codegen_py(function,*inputs,compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},
                       export_path=str(directory/'codegen'))
        except BaseException as error:
            write_json(diagnostic,{**report,'state':'failed','passed':False,'platform':'tt','error':str(error)})
            raise
        write_json(diagnostic,{**report,'state':'exported','passed':False,'platform':'tt'})
        report['state']='exported'
    else:
        compiled=jax.jit(function,backend='cpu')
        fixtures=[]
        count=5 if group=='box-box' or int(key.types[0])!=0 else 3
        recorded=[];recorded_hash=None
        if recorded_geometry:
            from pathlib import Path
            source=Path(recorded_geometry).resolve()
            recorded_hash=hashlib.sha256(source.read_bytes()).hexdigest()
            with np.load(source,allow_pickle=False) as archive:
                position=archive['geom_xpos'].astype('float32');rotation=archive['geom_xmat'].astype('float32')
            if position.shape!=(m.ngeom,3) or rotation.shape!=(m.ngeom,3,3) or not all(np.isfinite(v).all() for v in (position,rotation)):
                raise ValueError('Recorded geometry must contain finite complete original-model shape poses')
            recorded.append((position,rotation,f'Read-only recorded geometry {source}; diagnostic, not a task rollout'))
        if recorded_training:
            if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',recorded_training):raise ValueError('Invalid original training run')
            training=DATA/'decplm/training'/recorded_training
            evidence=read_json(training/'status.json',{})
            if not (evidence.get('state')=='failed' and evidence.get('physics_backend')=='native-ttnn'
                    and evidence.get('physics_cpu_fallback') is False):raise ValueError('Require a stopped actual native training failure')
            source=training/'error-state.npz';recorded_hash=hashlib.sha256(source.read_bytes()).hexdigest()
            with np.load(source,allow_pickle=False) as archive:
                recorded.append((archive['geom_xpos'].copy(),archive['geom_xmat'].copy(),
                                 f'Actual native original-training geometry from {recorded_training}; diagnostic only'))
        if recorded_run:
            if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',recorded_run):raise ValueError('Invalid recorded run ID')
            from .decplm_checkpoint import load
            run_directory=DATA/'decplm/rollouts'/recorded_run
            load(run_directory/'checkpoint.npz',DATA/'decplm',allow_physics_change=True)  # Read-only geometry diagnostic.
            source=run_directory/('states.npz' if recorded_controls is not None else 'error-state.npz')
            recorded_hash=hashlib.sha256(source.read_bytes()).hexdigest()
            with np.load(source,allow_pickle=False) as archive:
                if recorded_controls is None:
                    recorded.append((archive['geom_xpos'].copy(),archive['geom_xmat'].copy(),
                                     f'Actual NPU geometry from {recorded_run}; diagnostic only'))
                else:
                    for control in recorded_controls:
                        index=np.flatnonzero(archive['controls']==control)
                        if len(index)!=1:raise ValueError(f'Control {control} is not recorded in {recorded_run}')
                        d=mujoco.MjData(m);d.qpos[:]=archive['qpos'][index[0]];d.qvel[:]=archive['qvel'][index[0]]
                        mujoco.mj_forward(m,d)
                        recorded.append((d.geom_xpos.astype('float32'),d.geom_xmat.reshape(-1,3,3).astype('float32'),
                                         f'CPU FK of actual NPU state {recorded_run} control {control}; diagnostic only'))
            if not all(np.isfinite(x).all() for entry in recorded for x in entry[:2]):raise ValueError('Non-finite recorded geometry')
        if recorded_probe:
            if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',recorded_probe):raise ValueError('Invalid physics probe ID')
            probe=DATA/'decplm/failure-probe'/recorded_probe
            evidence=read_json(probe/'native.json',{})
            if evidence.get('state')!='recorded':raise ValueError('Physics probe did not finish')
            for step in evidence['steps']:
                with np.load(probe/step['file'],allow_pickle=False) as archive:
                    recorded.append((archive['geom_xpos'].copy(),archive['geom_xmat'].copy(),
                                     f'Actual NPU physics step {step["step"]} from probe {recorded_probe}; diagnostic only'))
            recorded_hash=hashlib.sha256(''.join(hashlib.sha256((probe/step['file']).read_bytes()).hexdigest()
                                               for step in evidence['steps']).encode()).hexdigest()
        for case in range(count+len(recorded)):
            initial=np.load(DATA/'decplm'/f'component-kinematics-metal-case{case if case<3 else 0}.npz')
            pos=initial['actual_2'].copy();rot=initial['actual_3'].copy()
            description='Verified NPU kinematics pose'
            if case>=count:
                pos,rot,description=recorded[case-count]
            elif case>=3 and group=='box-box':
                # Deliberate static collision fixtures ensure active pad/payload
                # contacts are tested. These geometry placements are not a
                # physical rollout, policy behavior, or evidence of task success.
                pad=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'robot0/ContactPad__collisions__contactpad_upper')
                payload=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'payload_box')
                angle=0.0 if case==3 else .18
                c,s=np.cos(angle),np.sin(angle)
                rot[pad]=np.asarray([[c,-s,0],[s,c,0],[0,0,1]])
                extent=np.sum(abs(rot[pad][0])*m.geom_size[pad])
                pos[pad]=pos[payload]+[m.geom_size[payload,0]+extent-.004,.02,.01]
                description='Static pad/payload overlap fixture; no dynamics or policy execution'
            elif case>=3:
                first,second=np.asarray(pairs,dtype='int32')[0,:2]
                angle=0. if case==3 else .18;c,s=np.cos(angle),np.sin(angle)
                rot[first]=np.eye(3);rot[second]=np.asarray([[c,-s,0],[s,c,0],[0,0,1]])
                # CAD mesh origins need not lie inside their hulls. Align
                # convex vertex centroids, which do, to exercise real overlap.
                centers=[]
                for side in (0,1):
                    centers.append(np.asarray(model.mesh_convex[key.data_ids[side]].vert).mean(0)
                                   if int(key.types[side])==7 else np.zeros(3))
                pos[second]=pos[first]+rot[first]@centers[0]-rot[second]@centers[1]
                description='Static overlap at original convex shape centroids; no dynamics or policy execution'
            np.savez(directory/f'input-{case}.npz',position=pos,rotation=rot)
            outputs=compiled(pos,rot)
            np.savez(directory/f'reference-{case}.npz',**{str(i):np.asarray(x) for i,x in enumerate(outputs)})
            fixtures.append({'case':case,'source':description,'contacts_within_margin':int(np.sum(np.asarray(outputs[0])<.001))})
            if 3<=case<count and group!='box-box':
                # Independent native MuJoCo geometry query on this diagnostic
                # fixture. No C query or fixture pose enters an NPU rollout.
                query=mujoco.MjData(m)
                query.geom_xpos[:]=pos;query.geom_xmat[:]=rot.reshape(-1,9)
                first,second=np.asarray(pairs,dtype='int32')[0,:2]
                signed=float(mujoco.mj_geomDistance(m,query,int(first),int(second),1.,None))
                first_dist=np.asarray(outputs[0])[:collision.ncon]
                fixtures[-1].update(independent_c_signed_distance_m=signed,
                                    first_pair_min_distance_m=float(np.min(first_dist)))
                if signed<-.0001 and not np.any(first_dist<0):
                    raise AssertionError('MJX missed independently confirmed convex overlap')
            if case>=count:fixtures[-1]['recorded_state_sha256']=recorded_hash
            print('REFERENCE',case,[x.shape for x in outputs],flush=True)
        report.update(state='reference_ready',fixtures=fixtures)
    write_json(directory/f'contract-{platform}.json',report)
    if lock:lock.close()


def run(group,conservative_deallocation=False,variant='default',large_repeat=False):
    os.environ['TT_VISIBLE_DEVICES']='0'
    import torch
    torch.set_num_threads(1)
    import ttnn
    directory=DATA/'decplm'/'contacts'/group
    if variant not in ('default','flat2d'):raise ValueError('Unknown collision variant')
    if variant!='default':directory=directory/variant
    graph=directory/'codegen'/'graph_0'
    sys.path.insert(0,str(graph));import utils
    spec=importlib.util.spec_from_file_location('decplm_collision_generated',graph/'main.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    report={**read_json(directory/'contract-tt.json'),'component':'contact-'+group,'runtime':'0.79.0',
            'state':'running','passed':False,'task_success':False,'cases':[],'checked_at':now(),
            'graph_sha256':hashlib.sha256((graph/'main.py').read_bytes()).hexdigest()}
    report['conservative_deallocation']=conservative_deallocation
    diagnostic_name=group+('-'+variant if variant!='default' else '')
    path=DATA/'decplm'/f'component-contact-{diagnostic_name}-metal.json';write_json(path,report)
    started=time.perf_counter();device=None
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        compatibility=ExitStack()
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            if conservative_deallocation:
                original=ttnn.deallocate
                def release(tensor,force=False):return original(tensor,False)
                compatibility.enter_context(patch.object(ttnn,'deallocate',release))
            initialize_constants(module,utils)
            if large_repeat:
                from .large_repeat_runtime import install
                from .decplm_parameter_world import digest
                install(module)
                report['large_repeat_adapter_sha256']=digest(os.path.join(os.path.dirname(__file__),'large_repeat_runtime.py'))
            from .generated_runtime import RUNTIME_AUDIT_VERSION
            report.update(runtime_audit_version=RUNTIME_AUDIT_VERSION,view_safe_deallocation=True,
                          logical_operand_dtypes_normalized=True,tensor_index_slice_readback_blocked=True)
            fixtures=read_json(directory/'contract-cpu.json').get('fixtures',[{'case':i} for i in range(3)])
            for fixture in fixtures:
                case=fixture['case']
                source=np.load(directory/f'input-{case}.npz')
                inputs=[ttnn.from_torch(torch.from_numpy(source[k]),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
                        for k in ('position','rotation')]
                with device_only(utils):outputs=module._main(inputs)
                actual=[ttnn.to_torch(x).numpy() for x in outputs]
                reference=np.load(directory/f'reference-{case}.npz')
                errors=[float(abs(a-reference[str(i)]).max()) if np.isfinite(a).all() else None for i,a in enumerate(actual)]
                # Noncontact manifold points/frames are not constraints and may
                # differ when separated boxes have tied separating axes. Keep
                # their raw errors, but validate physical contacts as unordered
                # manifolds independently for each original geometry pair.
                active_a=actual[0]<.001;active_b=reference['0']<.001
                contact_errors=[];matching=True
                slots=report['contact_slots']//report['geometry_pairs']
                for begin in range(0,len(active_a),slots):
                    ai=np.flatnonzero(active_a[begin:begin+slots])+begin
                    bi=np.flatnonzero(active_b[begin:begin+slots])+begin
                    if len(ai)!=len(bi):matching=False;continue
                    if not len(ai):continue
                    positions=np.linalg.norm(actual[1][ai,None,:]-reference['1'][None,bi,:],axis=-1)
                    # At most four manifold points: explicit assignment avoids
                    # accepting duplicate points through a nearest-only test.
                    import itertools
                    order=min(itertools.permutations(range(len(bi))),key=lambda p:max(positions[j,k] for j,k in enumerate(p)))
                    ids=bi[list(order)]
                    contact_errors.append([float(abs(actual[i][ai]-reference[str(i)][ids]).max()) for i in range(3)])
                active_errors=np.max(contact_errors,axis=0).tolist() if contact_errors else [0.,0.,0.]
                active_errors=[x if np.isfinite(x) else None for x in active_errors]
                finite=all(e is not None for e in errors)
                passed=finite and errors[0]<1e-4 and matching and max(active_errors)<1e-4
                report['cases'].append({**fixture,'max_errors':errors,'passed':passed,
                                        'active_contact_max_errors':active_errors,'contact_counts_match':matching,
                                        'active_contact_slots':int(active_a.sum()),
                                        'acceptance':'All distances; active contact manifolds per geometry pair, independent of corner ordering',
                                        'dynamic_cpu_readback_blocked':True,'outputs_on_device':all(ttnn.is_tensor_storage_on_device(x) for x in outputs)})
                np.savez(directory/f'actual-{case}.npz',**{str(i):a for i,a in enumerate(actual)})
                print('CASE',case,errors,'ACTIVE',active_errors,'SLOTS',int(active_a.sum()),flush=True);write_json(path,report)
                for x in outputs:ttnn.deallocate(x)
                assert passed,errors
            if int(report['types'][0])!=0 and not any(case['active_contact_slots'] for case in report['cases']):
                raise AssertionError('No active contact fixture was checked for this shape group')
            report.update(state='passed',passed=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}')
            traceback.print_exc();raise
        finally:
            report.update(wall_seconds=time.perf_counter()-started,checked_at=now());write_json(path,report)
            if large_repeat and report.get('passed'):
                # Historical worlds do not install this layout adapter. Publish
                # its native proof separately and leave their default gate shut.
                variant_path=DATA/'decplm'/f'component-contact-{diagnostic_name}-compact-metal.json'
                write_json(variant_path,report)
                write_json(path,{**report,'passed':False,'state':'requires_layout_adapter',
                    'native_variant_proof':variant_path.name})
            compatibility.close()
            if device is not None:ttnn.close_mesh_device(device)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['reference','export','run'])
    parser.add_argument('--recorded-run',help='Append actual failed-run geometry to CPU reference fixtures')
    parser.add_argument('--recorded-controls',help='Comma-separated completed controls; use CPU FK of recorded NPU states')
    parser.add_argument('--group',default='plane-sphere');parser.add_argument('--conservative-deallocation',action='store_true')
    parser.add_argument('--variant',choices=['default','flat2d'],default='default')
    parser.add_argument('--recorded-probe',help='Append every actual substep geometry from a completed failure probe')
    parser.add_argument('--recorded-training',help='Append actual geometry from a stopped original-training native failure')
    parser.add_argument('--recorded-geometry',help='Append complete geom_xpos/geom_xmat from an actual recorded NPZ')
    parser.add_argument('--large-repeat',action='store_true',help='Keep oversized broadcast intermediates row-major on device')
    parser.add_argument('--compact-edge-selection',action='store_true',help='Select winning edges from original compact arrays')
    args=parser.parse_args()
    if args.group not in GROUPS and not re.fullmatch(r'g\d+',args.group):parser.error('Use plane-sphere, box-box, or a gN contract group ID')
    if args.recorded_run and args.mode!='reference':parser.error('--recorded-run requires reference mode')
    if args.recorded_probe and (args.mode!='reference' or args.recorded_run):parser.error('--recorded-probe requires reference mode and no --recorded-run')
    if args.recorded_training and (args.mode!='reference' or args.recorded_run or args.recorded_probe):parser.error('--recorded-training requires reference mode and no other recorded source')
    if args.recorded_geometry and (args.mode!='reference' or args.recorded_run or args.recorded_probe or args.recorded_training):parser.error('--recorded-geometry requires reference mode and no other recorded source')
    recorded_controls=None
    if args.recorded_controls:
        if not args.recorded_run:parser.error('--recorded-controls requires --recorded-run')
        try:recorded_controls=[int(x) for x in args.recorded_controls.split(',')]
        except ValueError:parser.error('Recorded controls must be integers')
        if not recorded_controls or any(not 1<=x<=1500 for x in recorded_controls):parser.error('Invalid recorded controls')
    if args.mode=='run':run(args.group,args.conservative_deallocation,args.variant,args.large_repeat)
    else:export(args.group,'tt' if args.mode=='export' else 'cpu',args.recorded_run,recorded_controls,args.variant,args.recorded_probe,args.recorded_training,args.recorded_geometry,args.compact_edge_selection)


if __name__=='__main__':main()
