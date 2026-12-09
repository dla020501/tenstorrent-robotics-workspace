"""Native full-body -> TGS normal/friction row tensor-chain validation.

No full contact/drive solver or TGS integration claim. The inverse mass, contact
geometry and anchor levers are explicit independently checked numeric fixtures.
Actual device Jacobians/responses/velocities feed subsequent device row stages.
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
from .decplm_tgs_row_reference import checked_reference


def checked():
    directory=DATA/'decplm/tgs-rows';reference=checked_reference(directory)
    if len(reference.get('numeric_cases',[]))!=1 or len(reference.get('fixtures_sha256',{}))!=18:
        raise ValueError('Require all original-scene and branch TGS row fixtures')
    return directory,reference


def specifications():
    import mujoco
    from . import jax_tgs_rows as rows
    from . import jax_tgs_scene_rows as scene
    root=DATA/'decplm';directory,reference=checked()
    m=mujoco.MjModel.from_binary_path(str(root/'interval-wrenches/connected/properties.mjb'))
    schema=read_json(root/'runtime/schema.json')
    with np.load(root/'runtime/initial.npz') as a:pairs=a[str(schema['names']['contact.geom'])].astype(np.int32)
    result={}
    def register(name,fn,args):
        if name not in result:result[name]=(fn,[np.asarray(v,np.float32) for v in args])
    for step in range(8):
        with np.load(directory/f'normal-{step}.npz') as a:n={k:a[k].copy() for k in a.files}
        register('body_jacobian',rows.body_jacobian_function(m),[n[k] for k in ('cdof','subtree_com','xipos')])
        register('body_response',scene.body_response,[n['body_jacobian'],n['inverse_mass'],n['articulation_mask'],np.full(m.nbody,.025,np.float32),n['qvel']])
        register('normal_scene',scene.normal_function(m,pairs),[n[k] for k in ('contact','xipos','body_velocity','body_response','body_cfm','settings')])
        register('normal_step-7757',rows.normal_step,[n['prepared'],n['contact'][:,3:6],n['velocity'],n['motion'],n['previous'],n['solve_settings']])
        with np.load(directory/f'friction-{step}.npz') as a:f={k:a[k].copy() for k in a.files}
        count=len(f['normal'])
        register(f'friction_scene-{count}',scene.friction_prepare,[f['normal'],n['xipos'],f['lever'],n['body_velocity'],n['body_response'],n['body_cfm'],f['body_ids'],f['target_velocity'],f['settings']])
        register(f'friction_step-{count}',rows.friction_step,[f[k] for k in ('prepared','velocity','motion','previous','coefficients','elapsed','previous_broken')])
    with np.load(directory/'normal-branches.npz') as a:n={k:a[k].copy() for k in a.files}
    register('normal_prepare-64',rows.normal_prepare,[n[k] for k in ('contact','com','velocity','response','settings')])
    register('normal_step-64',rows.normal_step,[n['prepared'],n['contact'][:,3:6],n['velocity'],n['motion'],n['previous'],n['solve_settings']])
    with np.load(directory/'friction-branches.npz') as a:f={k:a[k].copy() for k in a.files}
    register('friction_prepare-64',rows.friction_prepare,[f[k] for k in ('normal','com','lever','velocity','response','target_velocity','settings')])
    register('friction_step-64',rows.friction_step,[f[k] for k in ('prepared','velocity','motion','previous','coefficients','elapsed','previous_broken')])
    return result


def export():
    directory,reference=checked();target=directory/'native-programs';target.mkdir(exist_ok=True)
    temporary=target/f'tmp-{os.getpid()}';temporary.mkdir(exist_ok=True)
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu',TMPDIR=str(temporary))
    site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    contract=dict(state='exporting',programs={},adapter_sha256=digest(__file__),
        reference_sha256=digest(directory/'reference.json'),task_success=False)
    path=target/'contract.json';write_json(path,contract)
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import jax
            from tt_jax import codegen_py
            from .jax_linalg import install_tt_lowerings
            from .decplm_parameter_operators import pruned
            cpu=jax.devices('cpu')[0];install_tt_lowerings()
            for name,(fn,args) in specifications().items():
                with jax.default_device(cpu):
                    module=str(jax.jit(fn).lower(*args).compiler_ir(dialect='stablehlo'))
                    if 'stablehlo.gather' in module:raise ValueError('Unsupported gather in TGS row graph '+name)
                    program,selection=pruned(fn,args)
                print('EXPORT_FULL_ORIGINAL_TGS_ROWS',name,selection,flush=True)
                codegen_py(program,*[jax.device_put(args[i],jax.devices('tt')[0]) for i in selection],
                    compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},
                    export_path=str(target/name/'codegen'))
                graph=target/name/'codegen/graph_0/main.py'
                (target/name/'source.stablehlo.mlir').write_text(module)
                contract['programs'][name]=dict(input_selection=selection,graph_sha256=digest(graph),
                    stablehlo_sha256=digest(target/name/'source.stablehlo.mlir'));write_json(path,contract)
            contract.update(state='exported')
        except BaseException as error:
            contract.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:write_json(path,{**contract,'checked_at':now()})
    return contract


def native():
    os.environ['TT_VISIBLE_DEVICES']='0'
    directory,reference=checked();target=directory/'native-programs';contract=read_json(target/'contract.json',{})
    if not (contract.get('state')=='exported' and contract.get('adapter_sha256')==digest(__file__)
            and contract.get('reference_sha256')==digest(directory/'reference.json') and len(contract.get('programs',{}))==14):
        raise ValueError('Require all current original-scene TGS row graphs')
    import torch,ttnn
    from .decplm_world import Program
    from .generated_runtime import device_only,RUNTIME_AUDIT_VERSION
    sys.path.insert(0,str(target/'body_jacobian/codegen/graph_0'));import utils
    report=dict(state='checking',passed=False,cases=[],full_scene_steps=0,reference_sha256=contract['reference_sha256'],
        graphs_sha256={},runtime_audit_version=RUNTIME_AUDIT_VERSION,physics_cpu_fallback=False,
        tgs_task_runtime_verified=False,complete_physx_tgs_verified=False,task_success=False,
        original_isaac_parameter_binding_verified=False,
        scope='Actual device full-body Jacobian/response/velocity -> TGS row preparation/isolated iteration; inverse mass, geometry and anchor inputs are sealed numeric fixtures, no whole solver/time integration credit')
    path=directory/'native.json';write_json(path,report);device=None;torch.set_num_threads(1)
    output_dir=directory/'native-outputs';output_dir.mkdir(exist_ok=True)
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            programs={}
            for name,info in contract['programs'].items():
                graph=target/name/'codegen/graph_0'
                if digest(graph/'main.py')!=info['graph_sha256']:raise ValueError('TGS row graph changed: '+name)
                programs[name]=Program(graph,utils);report['graphs_sha256'][name]=info['graph_sha256']
            def upload(v):return ttnn.from_torch(torch.from_numpy(np.asarray(v,np.float32).copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            def call(name,args,expected,*,tolerance=3e-5,exact=(),label='',connected=False):
                values=[args[i] if isinstance(args[i],ttnn.Tensor) else upload(args[i]) for i in contract['programs'][name]['input_selection']]
                with device_only(utils) as reads:outputs=programs[name](values)
                if len(outputs)!=len(expected):raise ValueError('TGS row output ABI mismatch')
                actual=[ttnn.to_torch(x).numpy().copy() for x in outputs]
                errors=[]
                for i,(a,b) in enumerate(zip(actual,expected)):
                    if not np.isfinite(a).all():raise FloatingPointError('Nonfinite native TGS row result')
                    np.testing.assert_allclose(a,b,rtol=tolerance,atol=tolerance,err_msg=label+'/'+name)
                    if i in exact:np.testing.assert_array_equal(a,b)
                    errors.append(float(abs(a-b).max()))
                if reads:raise AssertionError('TGS row kernel performed CPU tensor readback')
                output_file=f'{label}-{name}.npz'
                np.savez(output_dir/output_file,**{str(i):value for i,value in enumerate(actual)})
                report['cases'].append(dict(label=label,program=name,passed=True,max_reference_errors=errors,
                    native_input_from_previous_stage=connected,kernel_host_tensor_reads=len(reads),
                    file=output_file,output_sha256=digest(output_dir/output_file)))
                write_json(path,report);print('NATIVE_ORIGINAL_TGS_ROW_CHAIN',report['cases'][-1],flush=True)
                return outputs
            for step in range(8):
                with np.load(directory/f'normal-{step}.npz') as a:n={k:a[k].copy() for k in a.files}
                label=f'full-{step}'
                jac=call('body_jacobian',[n[k] for k in ('cdof','subtree_com','xipos')],[n['body_jacobian']],label=label,tolerance=2e-6)
                body=call('body_response',[jac[0],n['inverse_mass'],n['articulation_mask'],np.full(54,.025,np.float32),n['qvel']],
                    [n[k] for k in ('body_response','body_cfm','body_velocity')],label=label,tolerance=1e-4,connected=True)
                normal=call('normal_scene',[n['contact'],n['xipos'],body[2],body[0],body[1],n['settings']],
                    [n['prepared'],n['velocity']],label=label,connected=True)
                call('normal_step-7757',[normal[0],n['contact'][:,3:6],normal[1],n['motion'],n['previous'],n['solve_settings']],
                    [n[k] for k in ('normal_velocity','normal_impulse','normal_change')],label=label,connected=True)
                with np.load(directory/f'friction-{step}.npz') as a:f={k:a[k].copy() for k in a.files}
                count=len(f['normal'])
                friction=call(f'friction_scene-{count}',[f['normal'],n['xipos'],f['lever'],body[2],body[0],body[1],f['body_ids'],f['target_velocity'],f['settings']],
                    [f['prepared'],f['velocity']],label=label,connected=True)
                call(f'friction_step-{count}',[friction[0],friction[1],f['motion'],f['previous'],f['coefficients'],f['elapsed'],f['previous_broken']],
                    [f[k] for k in ('friction_velocity','friction_impulse','friction_broken','friction_change')],label=label,exact=(2,),connected=True)
                report['full_scene_steps']=step+1;write_json(path,report)
            with np.load(directory/'normal-branches.npz') as a:n={k:a[k].copy() for k in a.files}
            out=call('normal_prepare-64',[n[k] for k in ('contact','com','velocity','response','settings')],[n['prepared']],label='numeric-branches')
            call('normal_step-64',[out[0],n['contact'][:,3:6],n['velocity'],n['motion'],n['previous'],n['solve_settings']],
                [n[k] for k in ('normal_velocity','normal_impulse','normal_change')],label='numeric-branches',connected=True)
            with np.load(directory/'friction-branches.npz') as a:f={k:a[k].copy() for k in a.files}
            out=call('friction_prepare-64',[f[k] for k in ('normal','com','lever','velocity','response','target_velocity','settings')],[f['prepared']],label='numeric-branches')
            call('friction_step-64',[out[0],f['velocity'],f['motion'],f['previous'],f['coefficients'],f['elapsed'],f['previous_broken']],
                [f[k] for k in ('friction_velocity','friction_impulse','friction_broken','friction_change')],label='numeric-branches',exact=(2,),connected=True)
            if len(report['cases'])!=52 or report['full_scene_steps']!=8:raise ValueError('Incomplete native original-scene TGS row chain coverage')
            report.update(state='checked',passed=True,native_original_scene_tgs_row_chain_verified=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            write_json(path,{**report,'checked_at':now()})
            if device is not None:ttnn.close_mesh_device(device)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['export','run']);args=parser.parse_args()
    export() if args.mode=='export' else native()
