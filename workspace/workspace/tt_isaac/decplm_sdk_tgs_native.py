"""Actual native gates for resolved SDK settings in the complete original scene.

New graphs replace broadphase and add payload COM damping/caps. All inherited
mass/contact/joint/phase programs must have actual current native evidence.
CPU preflight can run while physical0 is occupied; export/run cannot.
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

from .storage import DATA,ROOT,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .decplm_tgs_variable_native import PHASE_FIELDS


def checked_cpu():
    from . import decplm_sdk_parameters as settings
    from .decplm_tgs_variable_native import checked as variable_checked
    sdk_dir,_,_=settings.checked()
    variable_dir,_,previous,old_contract=variable_checked()
    directory=DATA/'decplm/tgs-sdk-profile'
    report=read_json(directory/'reference.json',{})
    cases=report.get('scene_cases',[])
    if not (report.get('passed') and report.get('cpu_full_sdk_parameter_systems_verified')
            and report.get('sampled_mass_gains_materials_preserved')
            and len(cases)==8 and {c.get('case') for c in cases}==set(range(8))
            and all(c.get('passed') and c.get('full_scene_dofs')==54
                and c.get('position_iterations')==16 and c.get('velocity_iterations')==1
                and c.get('final_velocity_pose_clock_motion_drive_unchanged') for c in cases)
            and len(report.get('rigid_cases',[]))==1
            and report['rigid_cases'][0].get('passed') and report['rigid_cases'][0].get('count')==64):
        raise ValueError('Require complete full-scene SDK-settings CPU/source gates')
    expected={f'frame-{i}.npz' for i in range(8)}|{'rigid-branches.npz'}
    if set(report.get('fixtures_sha256',{}))!=expected or not report.get('inputs_sha256'):
        raise ValueError('SDK-profile CPU evidence is not completely sealed')
    for key in ('inputs_sha256','fixtures_sha256'):
        for name,sha in report[key].items():
            file=Path(name) if key=='inputs_sha256' else directory/name
            if not file.is_file() or digest(file)!=sha:raise ValueError('SDK-profile input/output changed: '+str(file))
    source=ROOT/'third_party/PhysX-5.4.2/physx/source/lowleveldynamics/src/DyBodyCoreIntegrator.h'
    if not source.is_file() or digest(source)!=report.get('rigid_oracle',{}).get('source_sha256'):
        raise ValueError('SDK-profile pinned rigid source changed')
    dependencies={**report['rigid_oracle']['foundation_headers_sha256'],
        **report['cpp_oracle']['source_rows']['source_sha256'],**report['cpp_oracle']['joint_source_sha256']}
    for name,sha in dependencies.items():
        if not Path(name).is_file() or digest(name)!=sha:raise ValueError('SDK-profile helper/header changed: '+name)
    return directory,report,previous,old_contract,variable_dir


def checked():
    from .decplm_tgs_variable_world import checked_native
    directory,report,previous,old_contract,variable_dir=checked_cpu()
    actual_dir,variable_contract=checked_native()
    if actual_dir!=variable_dir:raise ValueError('SDK profile inherited variable directory mismatch')
    return directory,report,previous,old_contract,variable_dir,variable_contract


def source_fingerprint():
    from . import decplm_sdk_tgs_world as world
    directory,_,previous,old_contract,variable_dir=checked_cpu()
    return dict(adapter_sha256=digest(__file__),world_sha256=digest(world.__file__),
        reference_sha256=digest(directory/'reference.json'),
        sdk_report_sha256=digest(DATA/'decplm/tgs-sdk-bindings/reference.json'),
        reused_contract_sha256=digest(previous/'native-programs/contract.json'),
        reused_graphs_sha256={n:p['graph_sha256'] for n,p in old_contract['programs'].items()},
        variable_reference_sha256=digest(variable_dir/'reference.json'),
        variable_adapter_sha256=digest(Path(__file__).with_name('decplm_tgs_variable_native.py')),
        variable_world_sha256=digest(Path(__file__).with_name('decplm_tgs_variable_world.py')))


def specifications():
    import mujoco
    from . import decplm_sdk_parameters as settings
    from . import jax_sdk_rigid_velocity as rigid
    from . import jax_tgs_broadphase as broadphase
    _,_,previous,_,_=checked_cpu()
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/interval-wrenches/connected/properties.mjb'))
    _,_,parameters=settings.checked(model)
    schema=read_json(DATA/'decplm/runtime/schema.json')
    with np.load(DATA/'decplm/runtime/initial.npz') as a:pairs=a[str(schema['names']['contact.geom'])].astype(np.int32)
    with np.load(previous/'frame-0.npz') as a:f={k:a[k].copy() for k in a.files}
    broad,_=broadphase.function(model,schema['groups'],pairs,parameters['contact_offset'])
    return dict(broadphase=(broad,[f['geom_xpos'],f['geom_xmat']]),
        rigid_payload=(rigid.function(model),[f['free_velocity'],f['jacobian'],f['upper'],settings.payload_settings(model,parameters)]))


def preflight():
    """Verify pruned compiler ABI without importing TT or opening a device."""
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import mujoco
    from . import physx_rigid_velocity_oracle as rigid_cpp
    from .decplm_parameter_operators import pruned
    directory,*_=checked_cpu()
    path=directory/'preflight.json'
    if path.exists():raise FileExistsError('Preserve previous SDK-profile preflight')
    report=dict(state='checking',passed=False,programs={},full_state_payload_cases=[],**source_fingerprint(),
        native_parameter_integration_verified=False,task_success=False)
    try:
        specs=specifications()
        for name,(fn,args) in specs.items():
            hlo=str(jax.jit(fn).lower(*args).compiler_ir(dialect='stablehlo'))
            if 'stablehlo.gather' in hlo:raise ValueError('Unsupported gather in SDK '+name)
            program,selection=pruned(fn,args)
            expected=jax.tree.leaves(fn(*args));actual=jax.tree.leaves(program(*[args[i] for i in selection]))
            if len(actual)!=len(expected):raise ValueError('Pruned SDK-profile ABI changed')
            for a,b in zip(actual,expected):np.testing.assert_array_equal(np.asarray(a),np.asarray(b))
            file=directory/(name+'.preflight.stablehlo.mlir');file.write_text(hlo)
            report['programs'][name]=dict(passed=True,input_selection=selection,outputs=len(actual),stablehlo_sha256=digest(file))
        model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/interval-wrenches/connected/properties.mjb'))
        lib,report['rigid_oracle']=rigid_cpp.build(directory/'preflight-rigid-oracle')
        with np.load(directory/'rigid-branches.npz') as a:velocities=a['velocity'].copy();settings=a['settings'].copy()
        _,_,previous,*_=checked_cpu()
        with np.load(previous/'frame-0.npz') as a:mass=a['mass'].copy()
        fn,args=specs['rigid_payload'];compiled=jax.jit(fn)
        initial,jacobian,factor,_=args;body=model.body('payload').id;dof=int(model.jnt_dofadr[model.body_jntadr[body]])
        jac=jacobian[body].reshape(6,54).astype(np.float64)
        inputs=[];outputs=[];changes=[];impulses=[]
        for index,(world,s) in enumerate(zip(velocities,settings)):
            value=initial.copy();value[dof:dof+6]=np.linalg.solve(jac[:,dof:dof+6],world.reshape(6)).astype(np.float32)
            actual=[np.asarray(v) for v in compiled(value,jacobian,factor,s)]
            expected=payload_reference(model,lib,value,jacobian,factor,s)
            for k in (0,3,4):np.testing.assert_allclose(actual[k],expected[k],rtol=2e-6,atol=2e-6)
            delta,impulse=payload_state_reference(value,actual,mass)
            np.testing.assert_array_equal(actual[1],delta)
            np.testing.assert_allclose(actual[2],impulse,rtol=2e-6,atol=2e-6)
            np.testing.assert_array_equal(actual[0][:dof],value[:dof])
            np.testing.assert_array_equal(actual[0][dof+6:],value[dof+6:])
            inputs.append(value);outputs.append(actual[0]);changes.append(actual[1]);impulses.append(actual[2])
            report['full_state_payload_cases'].append(dict(case=index,passed=True))
        file=directory/'payload-preflight.npz'
        np.savez(file,qvel=np.array(inputs),output=np.array(outputs),change=np.array(changes),impulse=np.array(impulses),
            settings=settings,jacobian=jacobian,factor=factor,mass=mass)
        report['payload_outputs']=dict(file=file.name,sha256=digest(file))
        report.update(state='checked',passed=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    return report


def checked_preflight():
    directory,*_=checked_cpu()
    report=read_json(directory/'preflight.json',{})
    if not (report.get('passed') and all(report.get(k)==v for k,v in source_fingerprint().items())
            and set(report.get('programs',{}))=={'broadphase','rigid_payload'}
            and all(p.get('passed') for p in report.get('programs',{}).values())
            and len(report.get('full_state_payload_cases',[]))==64
            and {c.get('case') for c in report['full_state_payload_cases']}==set(range(64))
            and all(c.get('passed') for c in report['full_state_payload_cases'])):
        raise ValueError('Require complete current SDK-profile CPU compiler preflight')
    output=report.get('payload_outputs',{})
    file=directory/'payload-preflight.npz'
    if output.get('file')!=file.name or not file.is_file() or digest(file)!=output.get('sha256'):
        raise ValueError('SDK-profile payload compiler preflight outputs changed')
    for name,p in report['programs'].items():
        file=directory/(name+'.preflight.stablehlo.mlir')
        if not file.is_file() or digest(file)!=p['stablehlo_sha256']:raise ValueError('SDK-profile preflight module changed')
    return report


def export():
    directory,_,previous,old_contract,variable_dir,variable_contract=checked()
    checked_preflight()
    target=directory/'native-programs';target.mkdir(exist_ok=True)
    path=target/'contract.json'
    if path.exists():raise FileExistsError('Preserve previous SDK-profile export evidence')
    temporary=target/f'tmp-{os.getpid()}';temporary.mkdir(exist_ok=True)
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu',TMPDIR=str(temporary))
    site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    with device_lock_path().open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        contract=dict(state='exporting',programs={},**source_fingerprint(),
            variable_contract_sha256=digest(variable_dir/'native-programs/contract.json'),
            variable_graphs_sha256={n:p['graph_sha256'] for n,p in variable_contract['programs'].items()},
            preflight_sha256=digest(directory/'preflight.json'),native_parameter_integration_verified=False,task_success=False)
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
                    if 'stablehlo.gather' in hlo:raise ValueError('Unsupported gather in SDK '+name)
                    program,selection=pruned(fn,args)
                print('EXPORT_SDK_TGS',name,selection,flush=True)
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
    values=checked();directory,_,_,_,variable_dir,variable_contract=values
    checked_preflight()
    contract=read_json(directory/'native-programs/contract.json',{})
    if not (contract.get('state')=='exported' and all(contract.get(k)==v for k,v in source_fingerprint().items())
            and contract.get('preflight_sha256')==digest(directory/'preflight.json')
            and contract.get('variable_contract_sha256')==digest(variable_dir/'native-programs/contract.json')
            and contract.get('variable_graphs_sha256')=={n:p['graph_sha256'] for n,p in variable_contract['programs'].items()}
            and set(contract.get('programs',{}))=={'broadphase','rigid_payload'}):
        raise ValueError('Require exact current SDK-profile native export contract')
    for name,p in contract['programs'].items():
        file=directory/f'native-programs/{name}/codegen/graph_0/main.py'
        if not file.is_file() or digest(file)!=p['graph_sha256']:raise ValueError('SDK-profile graph changed: '+name)
    return (*values,contract)


def payload_reference(model,lib,qvel,jacobian,factor,settings):
    """Independent six-dimensional linear solve plus unchanged C++ helper."""
    from .physx_rigid_velocity_oracle import velocity
    body=model.body('payload').id;dof=int(model.jnt_dofadr[model.body_jntadr[body]])
    jac=np.asarray(jacobian[body],np.float64).reshape(6,54)
    before=(jac@qvel).reshape(1,2,3).astype(np.float32)
    after=velocity(lib,before,np.zeros((1,3),np.float32),np.asarray(settings).reshape(1,7))
    final=np.asarray(qvel,np.float64).copy()
    if not np.array_equal(after,before):final[dof:dof+6]=np.linalg.solve(jac[:,dof:dof+6],after.reshape(6))
    change=final-qvel
    return [final,change,factor.T@(factor@change),before.reshape(2,3),after.reshape(2,3)]


def payload_state_reference(qvel,actual,mass):
    """Momentum follows the representable final state, including FP32 rounding.

    Final velocity and world COM states are compared independently to the C++
    helper/6x6 solve. Its ideal tiny delta need not be representable when a
    large initial speed changes by less than one FP32 ULP. Verify the recorded
    delta against the actual state difference, then its mass-weighted impulse.
    """
    delta=(np.asarray(actual[0],np.float32)-np.asarray(qvel,np.float32)).astype(np.float32)
    return delta,np.asarray(mass,np.float64)@delta.astype(np.float64)


def broadphase_reference(model,bounds,pairs,starts,offset,position,rotation):
    """Independent double-precision AABBs/plane gaps; no JAX implementation."""
    center=position.astype(np.float64)+np.einsum('bij,bj->bi',rotation.astype(np.float64),bounds[:,:3])
    extent=np.einsum('bij,bj->bi',abs(rotation.astype(np.float64)),bounds[:,3:])
    a,b=pairs.T;margin=offset[a]+offset[b]+2e-4
    flags=np.all(abs(center[a]-center[b])-extent[a]-extent[b]<=margin[:,None],axis=1)
    normal=rotation[a,:,2]
    gap=np.sum((center[b]-position[a])*normal,axis=1)-np.sum(extent[b]*abs(normal),axis=1)
    flags=np.where(model.geom_type[a]==0,gap<=margin,flags)
    return [flags.astype(np.uint32),(np.add.reduceat(flags.astype(int),starts)>0).astype(np.uint32)]


def native():
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='cpu')
    directory,reference,previous,old_contract,variable_dir,variable_contract,contract=checked_export()
    path=directory/'native.json'
    if path.exists():raise FileExistsError('Preserve previous variable-iteration native evidence')
    import torch,ttnn,mujoco
    from . import decplm_sdk_parameters as settings
    from . import physx_rigid_velocity_oracle as rigid_cpp
    from .decplm_world import Program
    from .generated_runtime import device_only,RUNTIME_AUDIT_VERSION
    from . import physx_tgs_island_oracle as cpp
    from . import physx_tgs_row_oracle as row
    from .decplm_tgs_island_reference import prepare_reference
    old_reference=read_json(previous/'reference.json')
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/interval-wrenches/connected/properties.mjb'))
    sdk_dir,sdk,parameters=settings.checked(model)
    params=settings.body_parameters(parameters);rigid_settings=settings.payload_settings(model,parameters)
    schema=read_json(DATA/'decplm/runtime/schema.json')
    with np.load(DATA/'decplm/runtime/initial.npz') as a:pairs=a[str(schema['names']['contact.geom'])].astype(np.int32)
    keys,inverse=np.unique(pairs,axis=0,return_inverse=True)
    groups=[np.flatnonzero(inverse==i) for i in range(len(keys))]
    offset=parameters['contact_offset'];rest=parameters['rest_offset']
    driver_pairs=np.concatenate([pairs[g['contact_start']:g['contact_stop']:g['slots_per_pair']] for g in schema['groups']])
    starts=np.r_[0,np.cumsum([g['pair_count'] for g in schema['groups']])[:-1]]
    bounds=model.geom_aabb.copy();bounds[model.geom_type==0]=0
    rigid_lib,rigid_oracle=rigid_cpp.build(directory/'native-rigid-oracle')
    lib,oracle=cpp.build(directory/'native-cpp-oracle')
    row_lib,_=row.build(directory/'native-row-oracle')
    patch_lib=ctypes.CDLL(str(DATA/'decplm/tgs-contact/cpp-oracle/libpatch_oracle.so'))
    patch_lib.prepare_patch.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int]+[ctypes.c_void_p]*5
    patch_lib.prepare_patch.restype=None
    sys.path.insert(0,str(previous/'native-programs/inertia/codegen/graph_0'));import utils
    torch.set_num_threads(1);device=None;last_call={}
    combined={name:(previous,info) for name,info in old_contract['programs'].items() if name!='integrate'}
    combined.update({name:(variable_dir,info) for name,info in variable_contract['programs'].items()})
    combined.update({name:(directory,info) for name,info in contract['programs'].items()})
    report=dict(state='checking',passed=False,pid=os.getpid(),scene_cases=[],phase_cases=[],payload_cases=[],calls=0,
        reference_sha256=digest(directory/'reference.json'),adapter_sha256=digest(__file__),
        export_contract_sha256=digest(directory/'native-programs/contract.json'),graphs_sha256={},
        cpp_oracle=oracle,rigid_oracle=rigid_oracle,runtime_audit_version=RUNTIME_AUDIT_VERSION,kernel_host_tensor_reads=0,
        physics_cpu_fallback=False,native_parameter_integration_verified=False,continuous_sdk_profile_verified=False,
        sampled_mass_gains_materials_preserved=True,complete_physx_tgs_verified=False,
        original_isaac_parameter_binding_verified=False,task_success=False,
        scope='Eight independent complete54DoF native16/1 systems with resolved SDK200Hz shape/body settings and native payload COM damping/caps. C++ comparisons read outputs only; no continuous task, original Kit or recursive articulation equivalence')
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
                last_call.update(name=name,args=args,actual=[])
                inputs=[v if isinstance(v,ttnn.Tensor) else upload(v) for v in (args[i] for i in combined[name][1]['input_selection'])]
                with device_only(utils) as reads:outputs=programs[name](inputs)
                if reads:raise AssertionError('Native SDK-profile solver read host physics tensors')
                actual=[read(x) for x in outputs]
                last_call['actual']=actual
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
                report['active_case']=case
                with np.load(previous/f'frame-{case}.npz') as a:f={k:a[k].copy() for k in a.files}
                np.testing.assert_array_equal(f['cfm_scale'],parameters['cfm_scale'])
                f['body_params']=params
                config=np.array([.005,.005/16,.5,-sdk['resolved_scene']['bounce_threshold'],0.,0.,
                    sdk['resolved_scene']['friction_offset'],sdk['resolved_scene']['friction_correlation']],np.float32)
                inertia,ih=call('inertia',[f[k] for k in ('upper','cdof','subtree_com','xipos','xquat','cfm_scale')],
                    [f[k] for k in ('inverse','jacobian','response','cfm','poses')],tolerance=2e-4)
                identity=float(np.linalg.norm(f['mass']@ih[0]-np.eye(54))/np.sqrt(54))
                if identity>=1e-4:raise AssertionError('Native SDK-profile inverse mass identity failed')
                if case==0:
                    # Exercise active damping/cap branches in the actual full
                    # generalized-state graph, not just small runtime speeds.
                    # This payload stage supplies zero gravity because the
                    # inherited native free-force program already applied it.
                    with np.load(directory/'rigid-branches.npz') as a:
                        branch_velocity=a['velocity'].copy();branch_settings=a['settings'].copy()
                    body=model.body('payload').id;dof=int(model.jnt_dofadr[model.body_jntadr[body]])
                    jac=ih[1][body].reshape(6,54).astype(np.float64)
                    branch_inputs=[];branch_outputs=[];branch_before=[];branch_after=[]
                    for index,(world,s) in enumerate(zip(branch_velocity,branch_settings)):
                        value=f['free_velocity'].copy()
                        value[dof:dof+6]=np.linalg.solve(jac[:,dof:dof+6],world.reshape(6)).astype(np.float32)
                        args=[value,inertia[1],f['upper'],s]
                        expected=payload_reference(model,rigid_lib,value,ih[1],f['upper'],s)
                        _,actual=call('rigid_payload',args)
                        expected[1],expected[2]=payload_state_reference(value,actual,f['mass'])
                        verify('rigid_payload',args,actual,expected,2e-6,exact=(1,))
                        np.testing.assert_array_equal(actual[0][:dof],value[:dof])
                        np.testing.assert_array_equal(actual[0][dof+6:],value[dof+6:])
                        branch_inputs.append(value);branch_outputs.append(actual[0])
                        branch_before.append(actual[3]);branch_after.append(actual[4])
                        report['payload_cases'].append(dict(case=index,passed=True,gravity_in_this_stage='zero; applied by free-force stage'))
                    file=outdir/'rigid-branches.npz'
                    np.savez(file,qvel=np.array(branch_inputs),settings=branch_settings,jacobian=ih[1],factor=f['upper'],
                        output=np.array(branch_outputs),world_before=np.array(branch_before),world_after=np.array(branch_after))
                    report['payload_branches']=dict(file=file.name,output_sha256=digest(file),count=64)
                scaled,_=call('initial_velocity',[f['old_velocity']],[f['scaled_velocity'],f['scaling']],tolerance=2e-6)
                free,fh=call('free',[inertia[0],f['smooth'],f['qpos'],scaled[0],f['ctrl'],f['stiffness'],f['damping'],np.array(.005,np.float32)],
                    [f['free_velocity'],f['without']])
                rigid,rh=call('rigid_payload',[free[0],inertia[1],f['upper'],rigid_settings])
                expected_rigid=payload_reference(model,rigid_lib,fh[0],ih[1],f['upper'],rigid_settings)
                expected_rigid[1],expected_rigid[2]=payload_state_reference(fh[0],rh,f['mass'])
                verify('rigid_payload',[free[0],inertia[1],f['upper'],rigid_settings],rh,expected_rigid,2e-6,exact=(1,))
                dof=int(model.jnt_dofadr[model.body_jntadr[model.body('payload').id]])
                np.testing.assert_array_equal(rh[0][:dof],fh[0][:dof])
                np.testing.assert_array_equal(rh[0][dof+6:],fh[0][dof+6:])
                flags,bh=call('broadphase',[f['geom_xpos'],f['geom_xmat']])
                expected_flags=broadphase_reference(model,bounds,driver_pairs,starts,offset,f['geom_xpos'],f['geom_xmat'])
                verify('broadphase',[f['geom_xpos'],f['geom_xmat']],bh,expected_flags,0.,exact=(0,1))
                qvel=rigid[0];prepared=[];selected_ids=[]
                for item in entry['managers']:
                    with np.load(previous/item['file']) as a:p={k:a[k].copy() for k in a.files}
                    original=[p['input.'+str(i)] for i in range(12)]
                    pair=keys[item['id']];original[11]=config.copy();original[11][4]=sum(offset[pair]);original[11][5]=sum(rest[pair])
                    if not np.any((original[0][:,6]<original[11][4])&(original[1]>0)):continue
                    selected_ids.append(item['id'])
                    selected,sh=call('select',[inertia[4],inertia[1],inertia[2],inertia[3],f['body_params'],p['body_ids']])
                    args=[original[0],original[1],*selected[:3],ttnn.reshape(selected[3],(2,)),qvel,*original[7:10],selected[4],original[11]]
                    expected=prepare_reference(patch_lib,row_lib,original[0],original[1],*sh[:3],sh[3].reshape(2),read(qvel),*original[7:10],sh[4],original[11])
                    values,host=call('prepare',args,expected,tolerance=3e-5,exact=(2,4,8,9,12))
                    if host[12][0]:raise RuntimeError('Native SDK-profile patch overflow')
                    prepared.append(dict(values=values,host=host,normal=upload(np.zeros((4,4),np.float32)),friction=upload(np.zeros((4,2,2),np.float32))))
                with np.load(DATA/f'decplm/interval-wrenches/connected/step-{case}.npz') as a:distance=a['contact.dist']
                required={i for i,slots in enumerate(groups) if np.any(distance[slots]<sum(offset[keys[i]]))}
                if not prepared or required!=set(selected_ids):raise ValueError('Native SDK profile original manager coverage incomplete')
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
                    if np.max(abs(actual[1])-jh[1])>1e-6:raise AssertionError('Native SDK-profile motor impulse cap exceeded')
                    old_position=read(qpos);expected_position=old_position.astype(np.float64)
                    mujoco.mj_integratePos(model,expected_position,read(qvel).astype(np.float64),float(ph[0]))
                    output,actual=call('advance',[qpos,qvel,clock,motion,phases[0]])
                    np.testing.assert_allclose(actual[0],expected_position,rtol=2e-6,atol=2e-6)
                    qpos,clock,motion=output
                    if i==16:
                        for x,y in zip([read(x) for x in (qpos,clock,motion,drive)],before_final[:4]):np.testing.assert_array_equal(x,y)
                np.testing.assert_allclose(read(clock),.005,rtol=0,atol=2e-9)
                final=read(qvel);balance=float(np.linalg.norm(f['mass']@(final-f['scaled_velocity'])-.005*fh[1]-impulse-rh[2])/max(1.,np.linalg.norm(impulse+rh[2])))
                if balance>=1e-4:raise AssertionError('SDK-profile native frame impulse balance failed')
                with np.load(directory/f'frame-{case}.npz') as a:
                    np.testing.assert_allclose(read(qpos),a['qpos'],rtol=2e-5,atol=2e-5)
                    np.testing.assert_allclose(final,a['qvel'],rtol=1e-4,atol=1e-3)
                filename=f'frame-{case}.npz'
                np.savez(outdir/filename,qpos=read(qpos),qvel=final,time=read(clock),motion=read(motion),drive=read(drive),low=read(low),high=read(high),impulse=impulse,
                    before_final_qpos=before_final[0],before_final_qvel=before_final[4],rigid_impulse=rh[2],
                    before_rigid_velocity=fh[0],free_velocity=rh[0],payload_world_before=rh[3],payload_world_after=rh[4],
                    broadphase_pairs=bh[0],broadphase_groups=bh[1],manager_ids=np.array(selected_ids,np.int32),
                    body_parameters=params,contact_offset=offset,rigid_settings=rigid_settings)
                report['scene_cases'].append(dict(case=case,passed=True,position_substeps=16,velocity_sweeps=1,
                    final_velocity_phase_pose_motion_clock_drive_unchanged=True,full_scene_dofs=54,
                    managers=len(prepared),manager_ids=selected_ids,body_settings_verified=True,
                    broadphase_pairs_checked=len(driver_pairs),broadphase_groups_checked=len(schema['groups']),
                    rigid_impulse_norm=float(np.linalg.norm(rh[2])),payload_preintegration_verified=True,
                    inverse_mass_identity_residual=identity,whole_frame_impulse_relative_residual=balance,
                    max_same_input_cpp_manager_velocity_error=max_error,final_velocity_change=float(abs(final-before_final[4]).max()),
                    file=filename,output_sha256=digest(outdir/filename)))
                write_json(path,report);print('NATIVE_SDK_SETTINGS_FULL_SCENE',report['scene_cases'][-1],flush=True)
            if not any(c['final_velocity_change']>1e-6 for c in report['scene_cases']):raise AssertionError('Native final velocity solve never exercised')
            report.update(state='checked',passed=True,native_parameter_integration_verified=True)
        except BaseException as error:
            if last_call and 'failed_comparison' not in report:
                failed=outdir/f'failed-{report["calls"]}-context.npz'
                np.savez(failed,**{'input.'+str(i):read(v) if isinstance(v,ttnn.Tensor) else np.asarray(v).copy()
                    for i,v in enumerate(last_call['args'])},
                    **{'actual.'+str(i):v for i,v in enumerate(last_call['actual'])})
                report['failed_context']=dict(program=last_call['name'],file=failed.name,output_sha256=digest(failed))
            report.update(state='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc());raise
        finally:
            if device is not None:ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['preflight','export','run','check']);args=parser.parse_args()
    if args.mode=='check':
        directory,report,*_=checked_cpu();print(dict(passed=report['passed'],full_scene_systems=len(report['scene_cases']),directory=str(directory)))
    elif args.mode=='preflight':preflight()
    elif args.mode=='export':export()
    else:native()
