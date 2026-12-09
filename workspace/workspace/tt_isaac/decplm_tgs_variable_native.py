"""Native variable-count TGS gates over all eight full original-scene systems.

Uses sealed existing native mass/contact/joint programs with runtime inputs;
exports new phase, contact-phase settings and variable pose advancement only.
Never preempts the current device owner. Numeric systems are not a new policy
episode, SDK recursive/batching fidelity or an installed Kit parameter query.
"""
import argparse
import ctypes
import fcntl
import os
from pathlib import Path
import site
import sys
import traceback

import numpy as np

from .storage import DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest

PHASE_FIELDS=('advance_dt','elapsed','normal_min_penetration','joint_settings',
              'position','velocity','active','last_position')


def checked():
    from .decplm_tgs_world import checked_native
    previous,old_contract,_=checked_native()
    directory=DATA/'decplm/tgs-variable-frame'
    report=read_json(directory/'reference.json',{})
    if not (report.get('passed') and report.get('cpu_variable_full_scene_systems_verified')
            and report.get('final_velocity_without_pose_advance_verified')
            and report.get('candidate_counts')==[16,1]
            and len(report.get('schedule_cases',[]))==10
            and {c.get('case') for c in report.get('scene_cases',[])}==set(range(8))
            and len(report.get('scene_cases',[]))==8
            and all(c.get('passed') and c.get('position_substeps')==16 and c.get('velocity_sweeps')==1
                and c.get('final_velocity_phase_pose_motion_clock_drive_unchanged')
                for c in report.get('scene_cases',[]))
            and all(c.get('passed') for c in report.get('schedule_cases',[]))):
        raise ValueError('Require complete full-scene variable-iteration CPU/source gates')
    for key in ('inputs_sha256','fixtures_sha256'):
        hashes=report.get(key,{})
        if not hashes:raise ValueError('Unsealed variable-iteration '+key)
        for name,sha in hashes.items():
            path=Path(name) if key=='inputs_sha256' else directory/name
            if key=='fixtures_sha256' and Path(name).name!=name:raise ValueError('Invalid variable-frame fixture path')
            if not path.is_file() or digest(path)!=sha:raise ValueError('Variable-iteration source/input changed: '+str(path))
    for name,sha in {**report['cpp_oracle']['source_rows']['source_sha256'],
                     **report['cpp_oracle']['joint_source_sha256']}.items():
        if not Path(name).is_file() or digest(name)!=sha:raise ValueError('Variable-iteration SDK dependency changed: '+name)
    return directory,report,previous,old_contract


def specifications():
    import mujoco
    import jax.numpy as jp
    from . import jax_tgs_variable_frame as variable
    directory,_,previous,_=checked()
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/interval-wrenches/connected/properties.mjb'))
    with np.load(previous/'frame-0.npz') as a:f={k:a[k].copy() for k in a.files}
    def phase(counts,dt,iteration):
        result=variable.phase(counts,dt,iteration)
        return tuple(result[name] for name in PHASE_FIELDS)
    def contact_settings(settings,min_pen):
        return jp.concatenate((settings[:,:1],jp.full((4,1),min_pen.reshape(())),settings[:,2:]),axis=1)
    return dict(
        phase=(phase,[np.array([16,1],np.float32),np.array(.005,np.float32),np.array(0.,np.float32)]),
        advance=(variable.advance_function(model),[f['qpos'],f['free_velocity'],np.array(0.,np.float32),
            np.zeros(54,np.float32),np.array(.0003125,np.float32)]),
        contact_settings=(contact_settings,[np.tile(np.array([-1.,-1e30,0.],np.float32),(4,1)),np.array(0.,np.float32)]))


def export():
    directory,_,previous,old_contract=checked()
    target=directory/'native-programs';target.mkdir(exist_ok=True)
    path=target/'contract.json'
    if path.exists():raise FileExistsError('Preserve previous variable-iteration export evidence')
    temporary=target/f'tmp-{os.getpid()}';temporary.mkdir(exist_ok=True)
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu',TMPDIR=str(temporary))
    site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    # Acquire BEFORE publishing export state or loading the TT backend.
    with device_lock_path().open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        contract=dict(state='exporting',programs={},adapter_sha256=digest(__file__),
            reference_sha256=digest(directory/'reference.json'),phase_fields=list(PHASE_FIELDS),
            reused_contract_sha256=digest(previous/'native-programs/contract.json'),
            reused_graphs_sha256={name:value['graph_sha256'] for name,value in old_contract['programs'].items()},
            native_iteration_runtime_verified=False,task_success=False)
        write_json(path,contract)
        try:
            import jax
            from tt_jax import codegen_py
            from .jax_linalg import install_tt_lowerings
            from .decplm_parameter_operators import pruned
            cpu=jax.devices('cpu')[0];install_tt_lowerings()
            with jax.default_device(cpu):specs=specifications()
            for name,(fn,args) in specs.items():
                with jax.default_device(cpu):
                    hlo=str(jax.jit(fn).lower(*args).compiler_ir(dialect='stablehlo'))
                    if 'stablehlo.gather' in hlo:raise ValueError('Unsupported gather in variable '+name)
                    program,selection=pruned(fn,args)
                print('EXPORT_VARIABLE_TGS',name,selection,flush=True)
                codegen_py(program,*[jax.device_put(args[i],jax.devices('tt')[0]) for i in selection],
                    compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},
                    export_path=str(target/name/'codegen'))
                graph=target/name/'codegen/graph_0/main.py'
                (target/name/'source.stablehlo.mlir').write_text(hlo)
                contract['programs'][name]=dict(input_selection=selection,graph_sha256=digest(graph))
                write_json(path,contract)
            contract['state']='exported'
        except BaseException as error:
            contract.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:write_json(path,{**contract,'checked_at':now()})
    return contract


def checked_export():
    directory,reference,previous,old_contract=checked()
    contract=read_json(directory/'native-programs/contract.json',{})
    if not (contract.get('state')=='exported' and contract.get('adapter_sha256')==digest(__file__)
            and contract.get('reference_sha256')==digest(directory/'reference.json')
            and contract.get('phase_fields')==list(PHASE_FIELDS)
            and contract.get('reused_contract_sha256')==digest(previous/'native-programs/contract.json')
            and contract.get('reused_graphs_sha256')=={name:p['graph_sha256'] for name,p in old_contract['programs'].items()}
            and set(contract.get('programs',{}))=={'phase','advance','contact_settings'}):
        raise ValueError('Require the exact current variable-iteration export contract')
    for name,p in contract['programs'].items():
        if digest(directory/f'native-programs/{name}/codegen/graph_0/main.py')!=p['graph_sha256']:
            raise ValueError('Variable-iteration graph changed: '+name)
    return directory,reference,previous,old_contract,contract


def native():
    os.environ['TT_VISIBLE_DEVICES']='0'
    directory,reference,previous,old_contract,contract=checked_export()
    path=directory/'native.json'
    if path.exists():raise FileExistsError('Preserve previous variable-iteration native evidence')
    import torch,ttnn,mujoco
    from .decplm_world import Program
    from .generated_runtime import device_only,RUNTIME_AUDIT_VERSION
    from . import physx_tgs_island_oracle as cpp
    from . import physx_tgs_row_oracle as row
    from .decplm_tgs_island_reference import prepare_reference
    old_reference=read_json(previous/'reference.json')
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/interval-wrenches/connected/properties.mjb'))
    lib,oracle=cpp.build(directory/'native-cpp-oracle')
    row_lib,_=row.build(directory/'native-row-oracle')
    patch_lib=ctypes.CDLL(str(DATA/'decplm/tgs-contact/cpp-oracle/libpatch_oracle.so'))
    patch_lib.prepare_patch.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int]+[ctypes.c_void_p]*5
    patch_lib.prepare_patch.restype=None
    sys.path.insert(0,str(previous/'native-programs/inertia/codegen/graph_0'));import utils
    torch.set_num_threads(1);device=None
    combined={name:(previous,info) for name,info in old_contract['programs'].items() if name!='integrate'}
    combined.update({name:(directory,info) for name,info in contract['programs'].items()})
    report=dict(state='checking',passed=False,pid=os.getpid(),scene_cases=[],phase_cases=[],calls=0,
        reference_sha256=digest(directory/'reference.json'),adapter_sha256=digest(__file__),
        export_contract_sha256=digest(directory/'native-programs/contract.json'),graphs_sha256={},
        cpp_oracle=oracle,runtime_audit_version=RUNTIME_AUDIT_VERSION,kernel_host_tensor_reads=0,
        physics_cpu_fallback=False,native_iteration_runtime_verified=False,complete_physx_tgs_verified=False,
        original_isaac_parameter_binding_verified=False,task_success=False,
        scope='Eight independent complete54DoF native16/1 systems with native mass/preparation/contact/joint/phase/advancement; C++ comparisons read outputs only. Not continuous task execution, SDK scheduling/batching fidelity, or Kit binding')
    outdir=directory/'native-outputs'
    with device_lock_path().open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write_json(path,report);outdir.mkdir(exist_ok=True)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            programs={name:Program(folder/f'native-programs/{name}/codegen/graph_0',utils) for name,(folder,_) in combined.items()}
            report['graphs_sha256']={name:program.graph_sha256 for name,program in programs.items()}
            def upload(value):
                return ttnn.from_torch(torch.from_numpy(np.asarray(value,np.float32).copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            def read(value):return ttnn.to_torch(value).numpy().copy()
            def verify(name,args,actual,expected,tolerance=5e-5,exact=()):
                try:
                    if len(expected)!=len(actual):raise ValueError('Variable '+name+' output ABI changed')
                    for i,(a,b) in enumerate(zip(actual,expected)):
                        np.testing.assert_allclose(a,b,rtol=tolerance,atol=tolerance,err_msg=name+'/'+str(i))
                        if i in exact:np.testing.assert_array_equal(a,b)
                except BaseException:
                    failed=outdir/f'failed-{report["calls"]}-{name}.npz'
                    inputs=[read(v) if isinstance(v,ttnn.Tensor) else np.asarray(v).copy() for v in args]
                    np.savez(failed,**{'input.'+str(i):v for i,v in enumerate(inputs)},
                        **{'actual.'+str(i):v for i,v in enumerate(actual)},
                        **{'expected.'+str(i):v for i,v in enumerate(expected)})
                    report['failed_comparison']=dict(program=name,call=report['calls'],file=failed.name,
                        output_sha256=digest(failed),rtol=tolerance,atol=tolerance,exact_fields=list(exact))
                    raise
            def call(name,args,expected=None,tolerance=5e-5,exact=()):
                inputs=[v if isinstance(v,ttnn.Tensor) else upload(v) for v in (args[i] for i in combined[name][1]['input_selection'])]
                with device_only(utils) as reads:outputs=programs[name](inputs)
                if reads:raise AssertionError('Native variable solver read host physics tensors')
                actual=[read(x) for x in outputs]
                if not all(np.isfinite(x).all() for x in actual):raise FloatingPointError('Nonfinite variable '+name)
                report['calls']+=1
                if expected is not None:
                    verify(name,args,actual,expected,tolerance,exact)
                return outputs,actual
            def phase(position,velocity,i):
                dt=np.float32(.005/position);elapsed=np.float32(min(i,position)*dt);v=i>=position
                expected=[np.array(0. if v else dt,np.float32),np.array(elapsed,np.float32),
                    np.array(0. if v else -np.finfo(np.float32).max,np.float32),
                    np.array([dt,2./np.sqrt(position),elapsed,v],np.float32),
                    np.array(not v,np.uint32),np.array(v,np.uint32),np.array(1,np.uint32),np.array(i==position-1,np.uint32)]
                return call('phase',[np.array([position,velocity],np.float32),np.array(.005,np.float32),np.array(i,np.float32)],expected,tolerance=2e-6,exact=(4,5,6,7))
            for position,velocity in ((1,0),(4,0),(4,1),(16,1),(2,3)):
                for i in range(position+velocity):phase(position,velocity,i)
                report['phase_cases'].append(dict(position=position,velocity=velocity,passed=True))
            for entry in old_reference['scene_cases']:
                case=entry['case']
                with np.load(previous/f'frame-{case}.npz') as a:f={k:a[k].copy() for k in a.files}
                config=f['config'].copy();config[1:3]=[.005/16,.5]
                inertia,ih=call('inertia',[f[k] for k in ('upper','cdof','subtree_com','xipos','xquat','cfm_scale')],
                    [f[k] for k in ('inverse','jacobian','response','cfm','poses')],tolerance=2e-4)
                identity=float(np.linalg.norm(f['mass']@ih[0]-np.eye(54))/np.sqrt(54))
                if identity>=1e-4:raise AssertionError('Native variable inverse mass identity failed')
                scaled,_=call('initial_velocity',[f['old_velocity']],[f['scaled_velocity'],f['scaling']],tolerance=2e-6)
                free,fh=call('free',[inertia[0],f['smooth'],f['qpos'],scaled[0],f['ctrl'],f['stiffness'],f['damping'],np.array(.005,np.float32)],
                    [f['free_velocity'],f['without']])
                qvel=free[0];prepared=[]
                for item in entry['managers']:
                    with np.load(previous/item['file']) as a:p={k:a[k].copy() for k in a.files}
                    original=[p['input.'+str(i)] for i in range(12)];original[11][1:3]=config[1:3]
                    selected,sh=call('select',[inertia[4],inertia[1],inertia[2],inertia[3],f['body_params'],p['body_ids']])
                    args=[original[0],original[1],*selected[:3],ttnn.reshape(selected[3],(2,)),qvel,*original[7:10],selected[4],original[11]]
                    expected=prepare_reference(patch_lib,row_lib,original[0],original[1],*sh[:3],sh[3].reshape(2),read(qvel),*original[7:10],sh[4],original[11])
                    values,host=call('prepare',args,expected,tolerance=3e-5,exact=(2,4,8,9,12))
                    if host[12][0]:raise RuntimeError('Native variable patch overflow')
                    prepared.append(dict(values=values,host=host,normal=upload(np.zeros((4,4),np.float32)),friction=upload(np.zeros((4,2,2),np.float32))))
                joint,jh=call('joint_prepare',[inertia[0],inertia[3],f['qpos'],f['ctrl'],f['stiffness'],f['damping'],config])
                qpos=upload(f['qpos']);clock=upload(np.array(0.,np.float32));motion=upload(np.zeros(54,np.float32))
                drive=upload(np.zeros(36,np.float32));low=upload(np.zeros(36,np.float32));high=upload(np.zeros(36,np.float32))
                impulse=np.zeros(54,np.float64);max_error=0.;before_final=None
                for i in range(17):
                    phases,ph=phase(16,1,i)
                    if i==16:before_final=[read(x) for x in (qpos,clock,motion,drive,qvel)]
                    for item in prepared:
                        p=item['values'];h=item['host'];before=read(qvel);motion_host=read(motion)
                        settings,settings_host=call('contact_settings',[p[11],phases[2]])
                        expected_settings=h[11].copy();expected_settings[:,1]=ph[2]
                        np.testing.assert_array_equal(settings_host[0],expected_settings)
                        old_normal=read(item['normal']);old_friction=read(item['friction'])
                        manager_args=[qvel,inertia[0],p[10],*p[:7],item['normal'],item['friction'],motion,settings[0],phases[1]]
                        output,actual=call('manager',manager_args)
                        expected_settings[:,2]=ph[1];body_motion=np.einsum('bin,n->bi',h[10],motion_host)
                        expected=cpp.manager(lib,before,f['mass'],h[10],*h[:7],old_normal,old_friction,body_motion,expected_settings)
                        verify('manager',manager_args,actual,expected)
                        max_error=max(max_error,float(abs(actual[0]-expected[0]).max()))
                        impulse+=actual[4];qvel=output[0];item.update(normal=output[1],friction=output[2])
                    delta,_=call('joint_motion',[motion])
                    args=[qvel,inertia[0],*joint[:6],delta[0],drive,low,high,phases[3]]
                    expected=cpp.joint(lib,model,read(qvel),ih[0],*jh[:6],read(delta[0]),read(drive),read(low),read(high),ph[3])
                    output,actual=call('joint',args,expected)
                    impulse+=actual[4];qvel,drive,low,high=output[:4]
                    if np.max(abs(actual[1])-jh[1])>1e-6:raise AssertionError('Native variable motor impulse cap exceeded')
                    old_position=read(qpos);expected_position=old_position.astype(np.float64)
                    mujoco.mj_integratePos(model,expected_position,read(qvel).astype(np.float64),float(ph[0]))
                    output,actual=call('advance',[qpos,qvel,clock,motion,phases[0]])
                    np.testing.assert_allclose(actual[0],expected_position,rtol=2e-6,atol=2e-6)
                    qpos,clock,motion=output
                    if i==16:
                        for x,y in zip([read(x) for x in (qpos,clock,motion,drive)],before_final[:4]):np.testing.assert_array_equal(x,y)
                np.testing.assert_allclose(read(clock),.005,rtol=0,atol=2e-9)
                final=read(qvel);balance=float(np.linalg.norm(f['mass']@(final-f['scaled_velocity'])-.005*fh[1]-impulse)/max(1.,np.linalg.norm(impulse)))
                if balance>=1e-4:raise AssertionError('Variable native frame impulse balance failed')
                with np.load(directory/f'frame-{case}.npz') as a:
                    np.testing.assert_allclose(read(qpos),a['qpos'],rtol=2e-5,atol=2e-5)
                    np.testing.assert_allclose(final,a['qvel'],rtol=1e-4,atol=1e-3)
                filename=f'frame-{case}.npz'
                np.savez(outdir/filename,qpos=read(qpos),qvel=final,time=read(clock),motion=read(motion),drive=read(drive),low=read(low),high=read(high),impulse=impulse,
                    before_final_qpos=before_final[0],before_final_qvel=before_final[4])
                report['scene_cases'].append(dict(case=case,passed=True,position_substeps=16,velocity_sweeps=1,
                    final_velocity_phase_pose_motion_clock_drive_unchanged=True,full_scene_dofs=54,
                    inverse_mass_identity_residual=identity,whole_frame_impulse_relative_residual=balance,
                    max_same_input_cpp_manager_velocity_error=max_error,final_velocity_change=float(abs(final-before_final[4]).max()),
                    file=filename,output_sha256=digest(outdir/filename)))
                write_json(path,report);print('NATIVE_VARIABLE_FULL_SCENE',report['scene_cases'][-1],flush=True)
            if not any(c['final_velocity_change']>1e-6 for c in report['scene_cases']):raise AssertionError('Native final velocity solve never exercised')
            report.update(state='checked',passed=True,native_iteration_runtime_verified=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc());raise
        finally:
            if device is not None:ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['export','run','check']);args=parser.parse_args()
    if args.mode=='check':
        directory,report,_,_=checked();print(dict(passed=report['passed'],full_scene_systems=len(report['scene_cases']),directory=str(directory)))
    elif args.mode=='export':export()
    else:native()
