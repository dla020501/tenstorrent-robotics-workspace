"""Original checkpoint inference and 200 Hz DCMotor/arm targets as NPU graphs."""
import argparse
import fcntl
import importlib.util
import os
import site
import sys
import time
import traceback
import numpy as np

from .generated_runtime import device_only,initialize_constants
from .storage import DATA,ROOT,now,read_json,write_json, device_lock_path


def functions(part):
    import jax.numpy as jnp
    if part in ('high','low'):
        weights=np.load(DATA/'decplm'/'policy-weights.npz')
        layers=[]
        for index in range(0,8,2):
            key=f'{part}.{index}.weight'
            if key in weights:layers.append((weights[key],weights[f'{part}.{index}.bias']))
        assert len(layers)==(3 if part=='high' else 4)
        def function(x):
            for index,(weight,bias) in enumerate(layers):
                x=x@jnp.asarray(weight).T+jnp.asarray(bias)
                if index<len(layers)-1:x=jnp.where(x>=0,x,jnp.expm1(jnp.minimum(x,0)))
            return x
        def reference(x):
            for index,(weight,bias) in enumerate(layers):
                x=x@weight.T+bias
                if index<len(layers)-1:x=np.where(x>=0,x,np.expm1(np.minimum(x,0)))
            return x
        return function,reference,None
    import mujoco
    sys.path.insert(0,str(ROOT/'Decentralized-Pinch-Lift-Move'))
    from decplm_mujoco.convert_assets import HOME_JOINT_POSITIONS,LEG_JOINT_NAMES,ARM_JOINT_NAMES,ARM_COMMAND_LIMITS
    m=mujoco.MjModel.from_binary_path(str(DATA/'decplm'/'scene-mjx.mjb'))
    spec=[]
    for joint in m.actuator_trnid[:,0]:
        full=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,int(joint));robot,name=full.split('/')
        arm=name in ARM_JOINT_NAMES
        spec.append({'agent':int(robot[-1]),'joint':name,'q':int(m.jnt_qposadr[joint]),'v':int(m.jnt_dofadr[joint]),
              'home':HOME_JOINT_POSITIONS[name],'action':(ARM_JOINT_NAMES if arm else LEG_JOINT_NAMES).index(name),
              'arm':arm,'bounds':ARM_COMMAND_LIMITS.get(name)})
    def formula(q,v,high,low,xp):
        output=[]
        for item in spec:
            a=item['agent'];k=item['action']
            if item['arm']:
                target=item['home']+.5*high[a,3+k]
                value=xp.clip(target,*item['bounds'])
            else:
                velocity=v[item['v']]
                requested=25*(item['home']+.25*low[a,k]-q[item['q']])-.5*velocity
                upper=xp.clip(23.5*(1-velocity/30),0,23.5)
                lower=xp.clip(-23.5*(1+velocity/30),-23.5,0)
                value=xp.clip(requested,lower,upper)
            output.append(value)
        return xp.stack(output)
    return lambda *x:formula(*x,jnp),lambda *x:formula(*x,np),spec


def prepare(part,export=False):
    directory=DATA/'decplm'/'control'/part;directory.mkdir(parents=True,exist_ok=True)
    os.environ['TT_VISIBLE_DEVICES']='0';os.environ['JAX_PLATFORMS']='tt,cpu' if export else 'cpu'
    lock=None
    if export:
        tmp=directory/f'tmp-{os.getpid()}';tmp.mkdir(exist_ok=True);os.environ['TMPDIR']=str(tmp)
        site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
        lock=device_lock_path().open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    import jax
    jax.devices('cpu')
    if export:
        from .jax_linalg import install_tt_lowerings
        install_tt_lowerings()
    function,reference,spec=functions(part)
    if spec:write_json(directory/'controller-spec.json',spec)
    report={'component':part,'task_success':False,'state':'running','passed':False,'checked_at':now()}
    path=DATA/'decplm'/f'component-{part}-control-{"export" if export else "cpu"}.json';write_json(path,report)
    try:
        if export:
            from tt_jax import codegen_py
            source=np.load(directory/'case-0.npz');inputs=[source[k] for k in source.files if k!='reference']
            codegen_py(function,*[jax.device_put(x,jax.devices('tt')[0]) for x in inputs],
                 compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},export_path=str(directory/'codegen'))
            report.update(state='exported')
        else:
            rng=np.random.default_rng(6);compiled=jax.jit(function,backend='cpu')
            initial=np.load(DATA/'decplm'/'initial.npz');errors=[]
            for case in range(3):
                if part=='controller':
                    q=initial['qpos'].astype('float32');v=initial['qvel'].astype('float32')
                    high=rng.uniform(-2,2,(2,9)).astype('float32');low=rng.uniform(-2,2,(2,12)).astype('float32')
                    if case:v=rng.uniform(-40,40,v.shape).astype('float32')
                    inputs=[q,v,high,low]
                else:inputs=[rng.normal(0,.5*case,(2,52 if part=='high' else 45)).astype('float32')]
                expected=reference(*inputs);actual=np.asarray(compiled(*inputs))
                error=float(abs(actual-expected).max());errors.append(error)
                assert np.allclose(actual,expected,rtol=1e-4,atol=1e-4),error
                np.savez(directory/f'case-{case}.npz',**{str(i):x for i,x in enumerate(inputs)},reference=expected)
            report.update(state='passed',passed=True,max_errors=errors)
            print('REFERENCE',part,errors,flush=True)
    except BaseException as error:
        report.update(state='failed',error=str(error));traceback.print_exc();raise
    finally:
        report['checked_at']=now();write_json(path,report)
        if lock:lock.close()


def run(part):
    os.environ['TT_VISIBLE_DEVICES']='0'
    import torch
    torch.set_num_threads(1)
    import ttnn
    directory=DATA/'decplm'/'control'/part;graph=directory/'codegen'/'graph_0';sys.path.insert(0,str(graph));import utils
    spec=importlib.util.spec_from_file_location('decplm_'+part,graph/'main.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    report={'component':part+'-control','runtime':'0.79.0','task_success':False,'state':'running','passed':False,'cases':[],'checked_at':now()}
    path=DATA/'decplm'/f'component-{part}-control-metal.json';write_json(path,report)
    device=None;started=time.perf_counter()
    with device_lock_path().open('w') as lock:
        report['state']='waiting_for_device';write_json(path,report)
        fcntl.flock(lock,fcntl.LOCK_EX)
        report['state']='running';write_json(path,report)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            initialize_constants(module,utils)
            for case in range(3):
                source=np.load(directory/f'case-{case}.npz')
                inputs=[ttnn.from_torch(torch.from_numpy(source[k]),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for k in source.files if k!='reference']
                with device_only(utils):outputs=module._main(inputs)
                actual=ttnn.to_torch(outputs[0]).numpy();finite=bool(np.isfinite(actual).all())
                error=float(abs(actual-source['reference']).max()) if finite else None
                passed=finite and np.allclose(actual,source['reference'],rtol=1e-4,atol=1e-4)
                report['cases'].append({'case':case,'max_error':error,'passed':bool(passed),'cpu_fallback_blocked':True,
                                      'on_device':ttnn.is_tensor_storage_on_device(outputs[0])})
                print('CASE',part,case,error,flush=True);write_json(path,report);assert passed,error
            report.update(state='passed',passed=True)
        except BaseException as error:
            report.update(state='failed',error=str(error));traceback.print_exc();raise
        finally:
            report.update(wall_seconds=time.perf_counter()-started,checked_at=now());write_json(path,report)
            if device is not None:ttnn.close_mesh_device(device)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['reference','export','run']);parser.add_argument('--part',choices=['high','low','controller'],default='controller');args=parser.parse_args()
    if args.mode=='run':run(args.part)
    else:prepare(args.part,args.mode=='export')
