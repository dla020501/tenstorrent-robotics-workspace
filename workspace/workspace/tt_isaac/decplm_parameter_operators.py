"""Guarded native gates for mutable contact weights and actuator gains.

These full-model numerical gates are separate from an actual task/DR training
run. They never preempt the existing device owner or supply CPU intermediates.
"""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import site
import sys

import numpy as np

from .storage import DATA,read_json,write_json,now,device_lock_path


def checked(component):
    if component=='contacts':
        from . import decplm_parameter_contacts as module
        count=lambda r:len(r.get('cases',[]))==16
    elif component=='mechanics':
        from . import decplm_parameter_mechanics as module
        count=lambda r:len(r.get('controller_cases',[]))==len(r.get('coupled_cases',[]))==16
    else:raise ValueError('Unknown mutable physics operator')
    root=DATA/'decplm';directory=root/f'parameterized-{component}';reference=read_json(directory/'reference.json',{})
    if not (reference.get('passed') and reference.get('policy')==module.POLICY
            and reference.get('source_sha256')==module.source_hashes() and count(reference)
            and reference.get('model_sha256')==hashlib.sha256((root/'scene-mjx.mjb').read_bytes()).hexdigest()
            and reference.get('fixtures_sha256')):
        raise ValueError('Mutable physics operator needs current complete CPU/independent reference gates')
    if component=='contacts' and reference.get('compact_contract_sha256')!=hashlib.sha256((root/'compact/contract.json').read_bytes()).hexdigest():
        raise ValueError('Mutable contact layout changed after CPU validation')
    if not reference.get('input_configuration_sha256'):raise ValueError('Mutable physics input layouts have not been sealed')
    for name,digest in reference['input_configuration_sha256'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Mutable physics input configuration changed: '+name)
    for name,digest in reference['fixtures_sha256'].items():
        if Path(name).name!=name or hashlib.sha256((directory/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Mutable physics fixture changed: '+name)
    return root,directory,reference,module


def pruned(function,examples):
    import jax
    from jax import core
    from jax._src.interpreters import partial_eval
    closed=jax.make_jaxpr(function)(*examples)
    program,constants_used,inputs_used=partial_eval.dce_jaxpr_consts(closed.jaxpr,[True]*len(closed.jaxpr.outvars))
    constants=[v for v,use in zip(closed.consts,constants_used) if use]
    selection=[i for i,use in enumerate(inputs_used) if use]
    def execute(*values):return core.eval_jaxpr(program,constants,*values)
    # The native ABI explicitly excludes unused proposal arguments, matching
    # codegen's pruning instead of guessing input positions from the full call.
    return execute,selection


def export(component):
    root,directory,reference,module=checked(component)
    target=directory/'native-programs';target.mkdir(exist_ok=True)
    temporary=target/f'tmp-{os.getpid()}';temporary.mkdir(exist_ok=True)
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu',TMPDIR=str(temporary))
    site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    contract={'state':'exporting','component':component,'policy':module.POLICY,'task_success':False,'programs':{},
        'reference_sha256':hashlib.sha256((directory/'reference.json').read_bytes()).hexdigest(),
        'adapter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    path=target/'contract.json';write_json(path,contract)
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import jax
            from tt_jax import codegen_py
            from .jax_linalg import install_tt_lowerings
            from .jax_mjx_compat import install
            cpu=jax.devices('cpu')[0];install_tt_lowerings();install()
            with jax.default_device(cpu):
                if component=='contacts':
                    import mujoco
                    from mujoco import mjx
                    from .decplm_broadphase import metadata
                    m=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));model=mjx.put_model(m)
                    full=mjx.make_data(m);contact,groups,_=metadata(model,full);full=full.replace(contact=contact)
                    selected=read_json(root/'compact/contract.json')['groups']
                    fn,info,_=module.kernel(model,full,[g for g in groups if g['id'] in selected])
                    if json_value(info)!=reference['contract']:raise ValueError('Mutable contact kernel ABI changed')
                    with np.load(directory/(reference['cases'][0]['prefix']+'-inputs.npz')) as a:
                        examples={'constraints':[a[str(i)].copy() for i in range(len(info['inputs']))]}
                    functions={'constraints':fn}
                else:
                    from .jax_parameter_mechanics import controller_function,coupled_functions
                    from .jax_box_projection import functions as projection_functions
                    m,model,state,spec,dofs,limits,control=module.configuration()
                    functions={'controller':controller_function(control),**coupled_functions(model,state,spec,dofs,limits)}
                    functions['project_initial'],functions['project_step']=projection_functions(m.nv,dofs,limits)
                    with np.load(directory/reference['controller_cases'][0]['file']) as a:controller=[a[str(i)].copy() for i in range(6)]
                    with np.load(directory/(reference['coupled_cases'][0]['prefix']+'-inputs.npz')) as a:
                        common=[a[str(i)].copy() for i in range(9)]
                        kp,kd=a['stiffness'].copy(),a['damping'].copy()
                        prepare=[kp,kd,*[a[k].copy() for k in ('mass','smooth','qpos','qvel','ctrl')]]
                        velocity=a['qvel'].copy()
                    zero=np.zeros(m.nv,dtype='float32')
                    examples={'controller':controller,'prepare':prepare,'proposal':[kp,kd,zero,*common],
                        'line':[kp,kd,zero,velocity,*common],'project_initial':[velocity],
                        'project_step':[velocity,np.eye(m.nv,dtype='float32'),velocity,zero]}
            for name,function in functions.items():
                program,selection=pruned(function,examples[name]);values=[examples[name][i] for i in selection]
                print('EXPORT_MUTABLE_OPERATOR',component,name,'input_selection',selection,flush=True)
                codegen_py(program,*[jax.device_put(value,jax.devices('tt')[0]) for value in values],
                    compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},
                    export_path=str(target/name/'codegen'))
                graph=target/name/'codegen/graph_0/main.py'
                contract['programs'][name]={'input_selection':selection,'graph_sha256':hashlib.sha256(graph.read_bytes()).hexdigest()}
                write_json(path,contract)
            contract['state']='exported'
        except BaseException as error:
            contract.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:write_json(path,{**contract,'checked_at':now()})
    return contract


def json_value(value):
    import json
    return json.loads(json.dumps(value))


def native(component):
    os.environ['TT_VISIBLE_DEVICES']='0'
    root,directory,reference,module=checked(component);target=directory/'native-programs'
    contract=read_json(target/'contract.json',{})
    if not (contract.get('state')=='exported' and contract.get('component')==component
            and contract.get('reference_sha256')==hashlib.sha256((directory/'reference.json').read_bytes()).hexdigest()
            and contract.get('adapter_sha256')==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()):
        raise ValueError('Mutable physics native ABI/source contract changed')
    import torch,ttnn,mujoco
    from .decplm_world import Program
    from .generated_runtime import device_only,RUNTIME_AUDIT_VERSION
    first=next(iter(contract['programs']));sys.path.insert(0,str(target/first/'codegen/graph_0'));import utils
    torch.set_num_threads(1);device=None
    report={'state':'checking','passed':False,'component':component,'policy':module.POLICY,'task_success':False,
        'npu_operator_execution_verified':False,'original_domain_randomization_verified':False,
        'physics_cpu_fallback':False,'runtime_audit_version':RUNTIME_AUDIT_VERSION,
        'controller_cases':[],'cases':[],'scope':reference['scope']}
    path=directory/'native.json';write_json(path,report)
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            programs={}
            for name,info in contract['programs'].items():
                graph=target/name/'codegen/graph_0'
                if hashlib.sha256((graph/'main.py').read_bytes()).hexdigest()!=info['graph_sha256']:
                    raise ValueError('Mutable physics generated graph changed: '+name)
                programs[name]=Program(graph,utils)
            def upload(value):return ttnn.from_torch(torch.from_numpy(np.asarray(value).copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            def call(name,values):return programs[name]([values[i] for i in contract['programs'][name]['input_selection']])
            if component=='contacts':
                for case in reference['cases']:
                    with np.load(directory/(case['prefix']+'-inputs.npz')) as a:values=[upload(a[str(i)]) for i in range(len(a.files))]
                    with device_only(utils) as reads:outputs=call('constraints',values)
                    with np.load(directory/(case['prefix']+'-reference.npz')) as a:
                        actual=[ttnn.to_torch(value).numpy().copy() for value in outputs]
                        for i,value in enumerate(actual):np.testing.assert_allclose(value,a[str(i)],rtol=1e-4,atol=1e-4)
                    item={'prefix':case['prefix'],'passed':True,'kernel_host_tensor_reads':len(reads)}
                    if reads:raise AssertionError('Contact constraint math performed CPU readback')
                    report['cases'].append(item);write_json(path,report);print('NATIVE_MUTABLE_CONTACT',item,flush=True)
                    np.savez(directory/(case['prefix']+'-native.npz'),**{str(i):v for i,v in enumerate(actual)})
            else:
                from .jax_implicit_drive import specification
                from .jax_velocity_limits import source_limits
                m=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));spec=specification(m);dofs,limits,_=source_limits(m)
                for case in reference['controller_cases']:
                    with np.load(directory/case['file']) as a:values=[upload(a[str(i)]) for i in range(6)];expected=a['reference'].copy()
                    with device_only(utils) as reads:actual=call('controller',values)[0]
                    actual=ttnn.to_torch(actual).numpy().copy();np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-4)
                    if reads:raise AssertionError('Mutable controller performed CPU readback')
                    report['controller_cases'].append({**case,'native_max_error':float(abs(actual-expected).max()),'kernel_host_tensor_reads':len(reads)})
                for case in reference['coupled_cases']:
                    with np.load(directory/(case['prefix']+'-inputs.npz')) as a:source={k:a[k].copy() for k in a.files}
                    data={key:upload(source[key]) for key in ('mass','smooth','qpos','qvel','ctrl','stiffness','damping')}
                    gain=[data['stiffness'],data['damping']];acc=upload(np.zeros(m.nv,dtype='float32'))
                    trailing=[upload(source[str(i)]) for i in range(4,9)];sweeps=0
                    with device_only(utils,allow_control_scalars=True) as reads:
                        without,intercept,free=call('prepare',[*gain,*[data[k] for k in ('mass','smooth','qpos','qvel','ctrl')]])
                        common=[data['mass'],without,free,intercept,*trailing]
                        for count in range(50):
                            proposed,metric=call('proposal',[*gain,acc,*common]);projected,active=call('project_initial',[proposed])
                            for inner in range(256):
                                projected,active,done,_=call('project_step',[proposed,metric,projected,active]);sweeps+=1
                                if utils.get_scalar_from_tensor(done):break
                            else:raise AssertionError('Mutable-gain native speed projection did not converge')
                            outputs=call('line',[*gain,acc,projected,*common]);acc=outputs[0]
                            if utils.get_scalar_from_tensor(outputs[4]):break
                        else:raise AssertionError('Mutable-gain native coupled solve did not converge')
                    values=[ttnn.to_torch(v).numpy().copy() for v in outputs];prepared=ttnn.to_torch(without).numpy().copy()
                    np.testing.assert_allclose(prepared,source['1'],rtol=1e-4,atol=1e-4)
                    with np.load(directory/(case['prefix']+'-reference.npz')) as expected:
                        for i in (0,1,2,3,6):np.testing.assert_allclose(values[i],expected[str(i)],rtol=3e-4,atol=1e-2)
                    inertial=source['mass'].astype('float64')@values[0]
                    scale=max(1.,np.linalg.norm(inertial),np.linalg.norm(prepared),np.linalg.norm(values[2]),np.linalg.norm(values[3]))
                    balance=float(np.linalg.norm(inertial-prepared-values[2]-values[3])/scale)
                    endpoint=source['qpos'][spec['positions']].astype('float64')+spec['dt']*values[6][spec['dofs']]
                    torque=np.clip(source['stiffness'].astype('float64')*(source['ctrl'][spec['actuators']]-endpoint)-source['damping']*values[6][spec['dofs']],-spec['maximum'],spec['maximum'])
                    error=float(np.max(abs(torque-values[3][spec['dofs']])));excess=float(np.max(abs(values[6][dofs])-limits))
                    maximum=float(np.max(abs(values[3][spec['dofs']])-spec['maximum']))
                    if not (balance<1e-4 and error<1e-4 and excess<5e-6 and maximum<1e-5):
                        raise AssertionError((case['prefix'],balance,error,excess,maximum))
                    item={'prefix':case['prefix'],'iterations':count+1,'projection_iterations':sweeps,
                        'independent_force_balance_relative_residual':balance,'independent_endpoint_motor_error_Nm':error,
                        'max_speed_excess_rad_s':excess,'max_torque_excess_Nm':maximum,
                        'control_flag_reads':len(reads),'passed':True}
                    report['cases'].append(item);write_json(path,report);print('NATIVE_MUTABLE_GAIN_COUPLED',item,flush=True)
                    np.savez(directory/(case['prefix']+'-native.npz'),**{str(i):v for i,v in enumerate(values)})
            report.update(state='checked',passed=True,npu_operator_execution_verified=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            write_json(path,{**report,'checked_at':now()})
            if device is not None:ttnn.close_mesh_device(device)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['export','run']);parser.add_argument('--component',choices=['contacts','mechanics'],required=True);args=parser.parse_args()
    result=export(args.component) if args.mode=='export' else native(args.component)
    raise SystemExit(0 if result.get('state') in {'exported','checked'} else 1)
