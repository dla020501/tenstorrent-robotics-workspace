"""Convergence gate on the actual contact systems from a failed task control."""
import argparse
import hashlib
import os

import numpy as np

from .storage import DATA, now, read_json, write_json


def force_balance(inputs, outputs):
    inertial=inputs[1].astype('float64')@outputs[0].astype('float64')
    smooth=inputs[2].astype('float64');reaction=outputs[2].astype('float64')
    return float(np.linalg.norm(inertial-smooth-reaction)/max(1.,np.linalg.norm(inertial),np.linalg.norm(smooth),np.linalg.norm(reaction)))


def reference(identifier):
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import mujoco
    from mujoco import mjx
    from .decplm_broadphase import metadata
    from .decplm_compact import subset_state
    from .jax_newton import iteration
    root=DATA/'decplm';probe=root/'failure-probe'/identifier
    report=read_json(probe/'native.json')
    if report.get('state')!='recorded':raise ValueError('Actual native failure evidence is not ready')
    directory=probe/'newton-delta';directory.mkdir(exist_ok=True)
    model_c=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
    model=mjx.put_model(model_c);full=mjx.make_data(model_c)
    contact,groups,_=metadata(model,full)
    contract=read_json(root/'compact/contract.json')
    state,_,_=subset_state(full.replace(contact=contact),[g for g in groups if g['id'] in contract['groups']])
    def function(acc,mass,smooth,free,friction,jac,weight,target):
        return iteration(model,state.replace(qM=mass,qfrc_smooth=smooth,qacc_smooth=free,
             contact=state.contact.replace(friction=friction),efc_J=jac,efc_D=weight,efc_aref=target),acc)
    compiled=jax.jit(function,backend='cpu')
    result={'state':'running','passed':False,'task_success':False,'cases':[],
            'solver_source_sha256':hashlib.sha256(__import__('pathlib').Path(__file__).with_name('jax_newton.py').read_bytes()).hexdigest(),
            'scope':'Original actual native contact matrices; offline solver convergence and force balance; no physical trajectory or task success'}
    path=directory/'reference.json';write_json(path,result)
    for step in report['steps']:
        source=np.load(probe/step['file'])
        inputs=[source['newton.input.'+str(i)] for i in range(8)]
        inputs[0]=inputs[3].copy()  # Same unconstrained initial acceleration as the runtime.
        np.savez(directory/f'inputs-{step["step"]}.npz',**{str(i):x for i,x in enumerate(inputs)})
        values=list(inputs)
        for count in range(50):
            outputs=compiled(*values);values[0]=outputs[0]
            if bool(outputs[3]):break
        outputs=[np.asarray(x) for x in outputs]
        balance=force_balance(inputs,outputs)
        item={'step':step['step'],'iterations':count+1,'converged':bool(outputs[3]),
              'relative_force_balance_residual':balance,
              'passed':bool(outputs[3]) and balance<1e-4}
        result['cases'].append(item)
        np.savez(directory/f'reference-{step["step"]}.npz',**{str(i):x for i,x in enumerate(outputs)})
        write_json(path,result);print('CPU_NEWTON_DELTA',item,flush=True)
    result.update(state='checked',passed=all(x['passed'] for x in result['cases']),checked_at=now())
    write_json(path,result)
    return result


def native(identifier):
    os.environ['TT_VISIBLE_DEVICES']='0'
    import fcntl,sys
    import torch,ttnn
    from .storage import device_lock_path
    from .decplm_world import Program
    from .generated_runtime import device_only
    root=DATA/'decplm';directory=root/'failure-probe'/identifier/'newton-delta'
    reference=read_json(directory/'reference.json')
    if not reference.get('passed'):raise ValueError('Actual solver CPU reference did not pass')
    from pathlib import Path
    if reference.get('solver_source_sha256')!=hashlib.sha256(Path(__file__).with_name('jax_newton.py').read_bytes()).hexdigest():
        raise ValueError('Actual solver CPU reference source changed')
    graph=root/'compact/newton/codegen/graph_0';sys.path.insert(0,str(graph));import utils
    report={'state':'running','passed':False,'task_success':False,'cases':[],
            'scope':reference['scope'],'physics_cpu_fallback':False}
    path=directory/'native.json';device=None
    torch.set_num_threads(1)
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            program=Program(graph,utils);report['graph_sha256']=program.graph_sha256
            for case in reference['cases']:
                number=case['step'];archive=np.load(directory/f'inputs-{number}.npz')
                inputs=[archive[str(i)] for i in range(8)]
                values=[ttnn.from_torch(torch.from_numpy(x.copy()),dtype=ttnn.float32,
                       layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for x in inputs]
                with device_only(utils,allow_control_scalars=True):
                    for count in range(50):
                        outputs=program(values);values[0]=outputs[0]
                        if utils.get_scalar_from_tensor(outputs[3]):break
                actual=[ttnn.to_torch(x).numpy().copy() for x in outputs]
                expected=np.load(directory/f'reference-{number}.npz')
                matches=all(np.allclose(actual[i],expected[str(i)],rtol=1e-4,atol=1e-2) for i in range(3))
                balance=force_balance(inputs,actual)
                entry={'step':number,'iterations':count+1,'converged':bool(actual[3]),
                       'arrays_match':matches,'relative_force_balance_residual':balance,
                       'max_errors_qacc_force_qfrc':[float(abs(actual[i]-expected[str(i)]).max()) for i in range(3)],
                       'passed':bool(actual[3]) and matches and balance<1e-4}
                report['cases'].append(entry);write_json(path,report);print('NATIVE_NEWTON_DELTA',entry,flush=True)
                np.savez(directory/f'actual-{number}.npz',**{str(i):x for i,x in enumerate(actual)})
            report.update(state='checked',passed=all(x['passed'] for x in report['cases']))
        finally:
            write_json(path,{**report,'checked_at':now()})
            if device is not None:ttnn.close_mesh_device(device)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--native',action='store_true')
    args=parser.parse_args()
    import re
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',args.run):parser.error('Invalid actual run')
    result=native(args.run) if args.native else reference(args.run)
    raise SystemExit(0 if result['passed'] else 1)
