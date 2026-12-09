"""Device coupled contact/motor systems for the complete original scene.

Four internal pose advances use native inverse mass, persistent patch/row
preparation, global contact impulses and all 36 joint constraints. Inputs are
independent recorded scene systems, not a continuous new task evaluation.
"""
import argparse
import fcntl
import os
from pathlib import Path
import site
import sys

import numpy as np

from .storage import DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .decplm_tgs_island_reference import checked_reference,checked_native_rows


def checked():
    checked_native_rows()
    directory=DATA/'decplm/tgs-island';reference=checked_reference(directory)
    return directory,reference


def specifications():
    import jax
    import mujoco
    from . import jax_tgs_manager as manager
    from . import jax_tgs_island as island
    from . import jax_tgs_broadphase as broadphase
    directory,reference=checked()
    m=mujoco.MjModel.from_binary_path(str(DATA/'decplm/interval-wrenches/connected/properties.mjb'))
    with np.load(directory/'frame-0.npz') as a:f={k:a[k].copy() for k in a.files}
    with np.load(directory/reference['scene_cases'][0]['managers'][0]['file']) as a:p={k:a[k].copy() for k in a.files}
    args=[p['input.'+str(i)] for i in range(12)]
    prepared=[p['output.'+str(i)] for i in range(13)]
    frames=manager.frame_functions(m)
    joint=[np.asarray(x) for x in jax.jit(frames['joint_prepare'])(f['inverse'],f['cfm'],f['qpos'],f['ctrl'],f['stiffness'],f['damping'],f['config'])]
    def select(poses,jac,response,cfm,parameters,ids):
        return tuple(manager.select_body(x,ids) for x in (poses,jac,response,cfm[:,None],parameters))
    b=p['body_ids'];selection=[f['poses'],f['jacobian'],f['response'],f['cfm'],f['body_params'],b]
    schema=read_json(DATA/'decplm/runtime/schema.json')
    with np.load(DATA/'decplm/runtime/initial.npz') as a:pairs=a[str(schema['names']['contact.geom'])].astype(np.int32)
    broad,_=broadphase.function(m,schema['groups'],pairs,f['contact_offset'])
    c=args[0];contact_frame=np.tile(np.eye(3,dtype=np.float32),(4,1,1));contact_frame[:,0,:]=c[:,3:6]
    return {
        'inertia':(manager.inertia_function(m),[f[k] for k in ('upper','cdof','subtree_com','xipos','xquat','cfm_scale')]),
        'initial_velocity':(frames['initial_velocity'],[f['old_velocity']]),
        'free':(frames['free'],[f['inverse'],f['smooth'],f['qpos'],f['scaled_velocity'],f['ctrl'],f['stiffness'],f['damping'],np.array(.005,np.float32)]),
        'select':(select,selection),'prepare':(manager.prepare_function(),args),
        'manager':(manager.manager_world,[f['free_velocity'],f['inverse'],prepared[10],*prepared[:7],np.zeros((4,4),np.float32),
            np.zeros((4,2,2),np.float32),np.zeros(54,np.float32),prepared[11],np.array(0.,np.float32)]),
        'joint_prepare':(frames['joint_prepare'],[f['inverse'],f['cfm'],f['qpos'],f['ctrl'],f['stiffness'],f['damping'],f['config']]),
        'joint_motion':(frames['joint_motion'],[np.zeros(54,np.float32)]),
        'joint':(island.joint_function(m),[f['free_velocity'],f['inverse'],*joint[:6],np.zeros(36,np.float32),np.zeros(36,np.float32),
            np.zeros(36,np.float32),np.zeros(36,np.float32),np.array([.00125,1.,0.,0.],np.float32)]),
        'integrate':(frames['integrate'],[f['qpos'],f['free_velocity'],np.array(0.,np.float32),np.zeros(54,np.float32)]),
        'writeback':(manager.writeback,[prepared[7],prepared[9],np.zeros(4,np.float32)]),
        'pack':(manager.pack_contact,[c[:,6],c[:,:3],contact_frame,args[9],args[11]]),
        'accumulate_spatial':(manager.accumulate_spatial,[np.zeros((54,6),np.float32),np.zeros((2,6),np.float32),b]),
        'finalize':(frames['finalize'],[f['free_velocity'],f['scaled_velocity'],np.zeros(54,np.float32),np.zeros(54,np.float32),
            np.zeros(36,np.float32),np.zeros((54,6),np.float32),np.array(.005,np.float32)]),
        'broadphase':(broad,[f['geom_xpos'],f['geom_xmat']])}


def export():
    directory,reference=checked();target=directory/'native-programs';target.mkdir(exist_ok=True)
    temporary=target/f'tmp-{os.getpid()}';temporary.mkdir(exist_ok=True)
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu',TMPDIR=str(temporary))
    site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    contract=dict(state='exporting',programs={},reference_sha256=digest(directory/'reference.json'),adapter_sha256=digest(__file__),task_success=False)
    path=target/'contract.json';write_json(path,contract)
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import jax
            from tt_jax import codegen_py
            from .jax_linalg import install_tt_lowerings
            from .decplm_parameter_operators import pruned
            cpu=jax.devices('cpu')[0];install_tt_lowerings()
            with jax.default_device(cpu):specs=specifications()
            for name,(function,examples) in specs.items():
                with jax.default_device(cpu):
                    module=str(jax.jit(function).lower(*examples).compiler_ir(dialect='stablehlo'))
                    if 'stablehlo.gather' in module:raise ValueError('Unsupported gather in coupled TGS '+name)
                    program,selection=pruned(function,examples)
                print('EXPORT_FULL_COUPLED_TGS',name,selection,flush=True)
                codegen_py(program,*[jax.device_put(examples[i],jax.devices('tt')[0]) for i in selection],
                    compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},export_path=str(target/name/'codegen'))
                graph=target/name/'codegen/graph_0/main.py';(target/name/'source.stablehlo.mlir').write_text(module)
                contract['programs'][name]=dict(input_selection=selection,graph_sha256=digest(graph));write_json(path,contract)
            contract['state']='exported'
        except BaseException as error:
            contract.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:write_json(path,{**contract,'checked_at':now()})
    return contract


def native():
    os.environ['TT_VISIBLE_DEVICES']='0'
    directory,reference=checked();target=directory/'native-programs';contract=read_json(target/'contract.json',{})
    if not (contract.get('state')=='exported' and contract.get('adapter_sha256')==digest(__file__)
            and contract.get('reference_sha256')==digest(directory/'reference.json') and len(contract.get('programs',{}))==15):
        raise ValueError('Require all current coupled original-scene TGS graphs')
    import torch,ttnn,mujoco
    from .decplm_world import Program
    from .generated_runtime import device_only,RUNTIME_AUDIT_VERSION
    from . import physx_tgs_island_oracle as cpp
    m=mujoco.MjModel.from_binary_path(str(DATA/'decplm/interval-wrenches/connected/properties.mjb'))
    lib,_=cpp.build(directory/'native-comparison-oracle')
    sys.path.insert(0,str(target/'inertia/codegen/graph_0'));import utils
    report=dict(state='checking',passed=False,scene_cases=[],calls=0,reference_sha256=contract['reference_sha256'],
        runtime_audit_version=RUNTIME_AUDIT_VERSION,graphs_sha256={},kernel_host_tensor_reads=0,physics_cpu_fallback=False,
        task_success=False,tgs_task_runtime_verified=False,complete_physx_tgs_verified=False,
        strict_all_joint_speed_bounds_verified=False,original_isaac_parameter_binding_verified=False,
        scope='Eight independent full recorded scene systems with device mass inversion/patch prep/contact and motor impulses/four pose advances; not a continuous original-task rollout')
    path=directory/'native.json';write_json(path,report);device=None;torch.set_num_threads(1)
    outdir=directory/'native-outputs';outdir.mkdir(exist_ok=True)
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            programs={}
            for name,info in contract['programs'].items():
                graph=target/name/'codegen/graph_0'
                if digest(graph/'main.py')!=info['graph_sha256']:raise ValueError('Coupled graph changed: '+name)
                programs[name]=Program(graph,utils);report['graphs_sha256'][name]=info['graph_sha256']
            def upload(value):return ttnn.from_torch(torch.from_numpy(np.asarray(value,np.float32).copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            def read(value):return ttnn.to_torch(value).numpy().copy()
            def call(name,args,expected=None,tolerance=5e-5,exact=()):
                inputs=[args[i] if isinstance(args[i],ttnn.Tensor) else upload(args[i]) for i in contract['programs'][name]['input_selection']]
                with device_only(utils) as reads:outputs=programs[name](inputs)
                if reads:raise AssertionError('Coupled TGS kernel performed host tensor readback')
                actual=[read(x) for x in outputs]
                if not all(np.isfinite(x).all() for x in actual):raise FloatingPointError('Nonfinite coupled TGS output')
                if expected is not None:
                    if len(expected)!=len(actual):raise ValueError('Coupled TGS output ABI changed')
                    for i,(a,b) in enumerate(zip(actual,expected)):
                        np.testing.assert_allclose(a,b,rtol=tolerance,atol=tolerance,err_msg=name+'/'+str(i))
                        if i in exact:np.testing.assert_array_equal(a,b)
                report['calls']+=1;return outputs,actual
            for case in reference['scene_cases']:
                index=case['case']
                with np.load(directory/f'frame-{index}.npz') as a:f={k:a[k].copy() for k in a.files}
                mass=f['mass']
                call('broadphase',[f['geom_xpos'],f['geom_xmat']],[f['broadphase_pairs'],f['broadphase_groups']],exact=(0,1))
                inertia,ia=call('inertia',[f[k] for k in ('upper','cdof','subtree_com','xipos','xquat','cfm_scale')],
                    [f[k] for k in ('inverse','jacobian','response','cfm','poses')],tolerance=2e-4)
                identity=float(np.linalg.norm(mass@ia[0]-np.eye(54))/np.sqrt(54))
                if identity>=1e-4:raise AssertionError('Native mass inversion violates independent C identity balance')
                scaled,sa=call('initial_velocity',[f['old_velocity']],[f['scaled_velocity'],f['scaling']],tolerance=2e-6)
                velocity,va=call('free',[inertia[0],f['smooth'],f['qpos'],scaled[0],f['ctrl'],f['stiffness'],f['damping'],np.array(.005,np.float32)],
                    [f['free_velocity'],f['without']])
                qvel=velocity[0];prepared=[]
                for item in case['managers']:
                    with np.load(directory/item['file']) as a:p={k:a[k].copy() for k in a.files}
                    original=[p['input.'+str(i)] for i in range(12)];bi=p['body_ids'].astype(np.int32)
                    selection,_=call('select',[inertia[4],inertia[1],inertia[2],inertia[3],f['body_params'],p['body_ids']])
                    args=[original[0],original[1],selection[0],selection[1],selection[2],selection[3],qvel,original[7],original[8],original[9],selection[4],original[11]]
                    # Selection returns CFM [2,1], prepare expects [2].
                    args[5]=ttnn.reshape(selection[3],(2,))
                    expected=[p['output.'+str(i)] for i in range(13)]
                    values,host=call('prepare',args,expected,exact=(2,4,8,9,12))
                    if host[12][0]:raise RuntimeError('Source friction patch overflow')
                    prepared.append(dict(id=item['id'],values=values,host=host,normal=upload(np.zeros((4,4),np.float32)),
                        friction=upload(np.zeros((4,2,2),np.float32)),broken=upload(np.zeros(4,np.float32))))
                joint,jh=call('joint_prepare',[inertia[0],inertia[3],f['qpos'],f['ctrl'],f['stiffness'],f['damping'],f['config']])
                motion=upload(np.zeros(54,np.float32));drive=upload(np.zeros(36,np.float32));low=upload(np.zeros(36,np.float32));high=upload(np.zeros(36,np.float32))
                qpos=upload(f['qpos']);clock=upload(np.array(0.,np.float32));impulse=np.zeros(54,np.float64)
                max_balance=0.;max_velocity_error=0.;substeps=[]
                for substep in range(4):
                    elapsed=np.array(substep*.00125,np.float32)
                    for p in prepared:
                        v=p['values'];h=p['host'];before=read(qvel);motion_host=read(motion)
                        args=[qvel,inertia[0],v[10],*v[:7],p['normal'],p['friction'],motion,v[11],elapsed]
                        previous_normal=read(p['normal']);previous_friction=read(p['friction'])
                        outputs,actual=call('manager',args)
                        settings=h[11].copy();settings[:,2]=elapsed;body_motion=np.einsum('bin,n->bi',h[10],motion_host)
                        expected=cpp.manager(lib,before,mass,h[10],*h[:7],previous_normal,previous_friction,body_motion,settings)
                        for i,(a,b) in enumerate(zip(actual,expected)):np.testing.assert_allclose(a,b,rtol=5e-5,atol=5e-5,err_msg='native manager '+str(i))
                        np.testing.assert_array_equal(actual[3],expected[3])
                        balance=float(np.linalg.norm(mass@(actual[0]-before)-actual[4])/max(1.,np.linalg.norm(actual[4])))
                        if balance>=1e-4:raise AssertionError('Native manager violates whole-articulation momentum balance')
                        max_balance=max(max_balance,balance);max_velocity_error=max(max_velocity_error,float(abs(actual[0]-expected[0]).max()))
                        impulse+=actual[4];qvel=outputs[0];p.update(normal=outputs[1],friction=outputs[2],broken=outputs[3])
                    delta,_=call('joint_motion',[motion])
                    args=[qvel,inertia[0],*joint[:6],delta[0],drive,low,high,np.array([.00125,1.,float(elapsed),0.],np.float32)]
                    before=read(qvel)
                    expected=cpp.joint(lib,m,before,ia[0],*jh[:6],read(delta[0]),read(drive),read(low),read(high),args[-1])
                    outputs,actual=call('joint',args,expected)
                    balance=float(np.linalg.norm(mass@(actual[0]-before)-actual[4])/max(1.,np.linalg.norm(actual[4])))
                    if balance>=1e-4:raise AssertionError('Native joint sweep violates whole-articulation momentum balance')
                    impulse+=actual[4];qvel,drive,low,high=outputs[:4]
                    if np.max(abs(actual[1])-jh[1])>1e-6:raise AssertionError('Native total-frame motor impulse cap exceeded')
                    old_position=read(qpos);outputs,actual=call('integrate',[qpos,qvel,clock,motion])
                    expected_position=old_position.astype(np.float64);mujoco.mj_integratePos(m,expected_position,read(qvel).astype(np.float64),.00125)
                    np.testing.assert_allclose(actual[0],expected_position,rtol=2e-6,atol=2e-6)
                    qpos,clock,motion=outputs;dofs=m.jnt_dofadr[np.flatnonzero(m.jnt_type==3)]
                    substeps.append(dict(substep=substep,time=float(actual[1]),max_speed_excess=float(np.max(abs(read(qvel)[dofs])-jh[2]))))
                final=read(qvel);residual=mass@(final-f['scaled_velocity'])-.005*va[1]-impulse
                balance=float(np.linalg.norm(residual)/max(1.,np.linalg.norm(impulse),np.linalg.norm(.005*va[1])))
                if balance>=1e-4:raise AssertionError('Native complete frame violates source force/impulse accounting')
                cookies={}
                for p in prepared:
                    v=p['values'];expected=p['host'][7].copy();expected[:,0]=p['host'][9]@read(p['broken'])
                    written,_=call('writeback',[v[7],v[9],p['broken']],[expected],exact=(0,))
                    cookies['cookie.'+str(p['id'])]=read(written[0])
                with np.load(directory/f'frame-{index}-reference.npz') as a:
                    np.testing.assert_allclose(read(qpos),a['qpos'],rtol=2e-5,atol=2e-5)
                    np.testing.assert_allclose(final,a['qvel'],rtol=1e-4,atol=1e-3)
                file=f'frame-{index}.npz';np.savez(outdir/file,qpos=read(qpos),qvel=final,motion=read(motion),drive=read(drive),low=read(low),high=read(high),impulse=impulse,**cookies)
                entry=dict(case=index,passed=True,managers=len(prepared),mass_inverse_identity_residual=identity,
                    max_manager_momentum_relative_residual=max_balance,whole_frame_momentum_relative_residual=balance,
                    max_original_cpp_manager_velocity_error=max_velocity_error,substeps=substeps,file=file,output_sha256=digest(outdir/file))
                report['scene_cases'].append(entry);write_json(path,report);print('NATIVE_FULL_ORIGINAL_COUPLED_TGS_ISLAND',entry,flush=True)
            if len(report['scene_cases'])!=8:raise ValueError('Incomplete original scene systems')
            report.update(state='checked',passed=True,native_coupled_original_scene_systems_verified=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            write_json(path,{**report,'checked_at':now()})
            if device is not None:ttnn.close_mesh_device(device)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['export','run']);args=parser.parse_args()
    export() if args.mode=='export' else native()
