"""Verify a contact Newton step on the full real model's reference snapshot.

CPU simulation prepares an explicitly independent validation fixture only. The
NPU program receives its arrays and computes the Newton equations itself, with
runtime host physics/readback blocked. This is not a complete task rollout.
"""
import argparse
import fcntl
import importlib.util
import os
import site
import sys
import time
import traceback

import numpy as np

from .generated_runtime import initialize_constants,device_only
from .storage import DATA,now,read_json,write_json, device_lock_path

DIRECTORY=DATA/'decplm'/'contact-solver'


def prepare(export=False):
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    os.environ['TT_VISIBLE_DEVICES']='0';os.environ['JAX_PLATFORMS']='tt,cpu' if export else 'cpu'
    lock=None
    if export:
        tmp=DIRECTORY/f'tmp-{os.getpid()}';tmp.mkdir(exist_ok=True);os.environ['TMPDIR']=str(tmp)
        site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
        lock=device_lock_path().open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    import jax
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import solver
    from .jax_contact_solver import elliptic_gradient,elliptic_hessian
    from .mjx_partition import DataStage
    cpu=jax.devices('cpu')[0]
    if export:
        from .jax_linalg import install_tt_lowerings
        install_tt_lowerings()
    m=mujoco.MjModel.from_binary_path(str(DATA/'decplm'/'scene-mjx.mjb'))
    d=mujoco.MjData(m);initial=np.load(DATA/'decplm'/'initial.npz')
    for key in ('qpos','qvel','ctrl'):getattr(d,key)[:]=initial[key]
    # Reference-fixture generation, not the NPU engine's stepping path.
    for _ in range(8):mujoco.mj_step(m,d)
    mujoco.mj_forward(m,d)
    with jax.default_device(cpu):
        model=mjx.put_model(m);state=mjx.put_data(m,d)
        # A tangential Newton trial activates the elliptic friction cone's
        # curved (middle) zone. Testing only vertical support would leave the
        # cone Hessian zero and would not exercise the new block algebra.
        trial=state.qacc_smooth.at[0].add(25.0)
        state=state.replace(qacc=trial)
        context=solver.Context.create(model,state,grad=False)
    tree=(state,context)
    stage=DataStage('contact_gradient',model,tree,
                    lambda model,pair:(pair[0],elliptic_gradient(model,*pair)))
    leaves,_=jax.tree_util.tree_flatten(tree)
    if export:
        from tt_jax import codegen_py
        inputs=[jax.device_put(leaves[i],jax.devices('tt')[0]) for i in stage.inputs]
        print('EXPORT',stage.info,flush=True)
        codegen_py(stage.function,*inputs,compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},
                   export_path=str(DIRECTORY/'codegen'))
        write_json(DIRECTORY/'contract.json',stage.info)
    else:
        np.savez(DIRECTORY/'inputs.npz',**{str(i):np.asarray(leaves[i]) for i in stage.inputs})
        result=stage.run_cpu(tree)[1]
        jac=np.asarray(state.efc_J,dtype='float64')
        weight=np.asarray(state.efc_D)*np.asarray(context.active)
        expected=np.asarray(state.qM,dtype='float64')+(jac.T*weight)@jac
        dims=state.contact.dim[state.contact.dim>1];addresses=state.contact.efc_address[state.contact.dim>1]
        blocks=np.asarray(context.h)
        for n,(dim,addr) in enumerate(zip(dims,addresses)):
            h=blocks[n,:dim,:dim]
            if not np.any(h):continue
            block=jac[addr:addr+dim];expected+=block.T@h@block
        actual=np.asarray(jax.jit(lambda d,c:elliptic_hessian(model,d,c),backend='cpu')(state,context))
        h_error=float(abs(actual-expected).max())
        grad=np.asarray(context.Ma-state.qfrc_smooth-context.qfrc_constraint)
        reference=np.linalg.solve(expected,grad)
        residual=float(np.linalg.norm(expected@np.asarray(result.Mgrad)-grad)/max(np.linalg.norm(grad),1))
        active_cones=int(np.sum(np.any(blocks!=0,axis=(1,2))))
        assert active_cones>0,'Reference fixture did not exercise elliptic friction curvature'
        assert np.allclose(actual,expected,rtol=1e-4,atol=1e-4),(h_error,residual)
        assert residual<1e-4,residual
        np.savez(DIRECTORY/'reference.npz',gradient=grad,preconditioned=reference,hessian=expected)
        write_json(DIRECTORY/'reference.json',{'passed':True,'state':'reference_ready','task_success':False,
                   'fixture_source':'Independent CPU MuJoCo reference after 8 steps, not the NPU simulation backend',
                   'npu_physics_rollout':False,'cpu_active_constraints':int(d.nefc),'fixed_constraint_rows':int(state.nefc),
                   'trial':'25 m/s² payload tangential Newton iterate; no pose changes or policy rollout',
                   'nonzero_friction_cone_hessians':active_cones,
                   'max_hessian_error':h_error,'relative_force_residual':residual,'checked_at':now(),
                   'scope':'Elliptic Newton Hessian/gradient only; no line search, integration, policy or task success'})
        print('REFERENCE',h_error,residual,'ACTIVE',d.nefc,flush=True)
    if lock:lock.close()


def run():
    os.environ['TT_VISIBLE_DEVICES']='0'
    import torch
    torch.set_num_threads(1)
    import ttnn
    graph=DIRECTORY/'codegen'/'graph_0';sys.path.insert(0,str(graph));import utils
    spec=importlib.util.spec_from_file_location('decplm_contact_gradient',graph/'main.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    report={'component':'contact-newton-gradient','runtime':'0.79.0','state':'running','passed':False,'task_success':False,
            'scope':'Independent reference-fixture Newton step, not a full contact solve or task rollout','checked_at':now()}
    path=DATA/'decplm'/'component-contact-solver-metal.json';write_json(path,report)
    started=time.perf_counter();device=None
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            initialize_constants(module,utils)
            source=np.load(DIRECTORY/'inputs.npz');contract=read_json(DIRECTORY/'contract.json')
            inputs=[ttnn.from_torch(torch.from_numpy(source[str(i)].astype('float32')),dtype=ttnn.float32,
                                    layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for i in contract['input_leaves']]
            print('READY',time.perf_counter()-started,flush=True)
            with device_only(utils):outputs=module._main(inputs)
            gradient,preconditioned=[ttnn.to_torch(x).numpy() for x in outputs]
            reference=np.load(DIRECTORY/'reference.npz')
            np.savez(DIRECTORY/'actual.npz',gradient=gradient,preconditioned=preconditioned)
            finite=bool(np.isfinite(gradient).all() and np.isfinite(preconditioned).all())
            error=float(abs(gradient-reference['gradient']).max()) if finite else None
            residual=float(np.linalg.norm(reference['hessian']@preconditioned-reference['gradient'])/max(np.linalg.norm(reference['gradient']),1)) if finite else None
            report.update(finite=finite,max_gradient_error=error,relative_force_residual=residual,
                          dynamic_cpu_readback_blocked=True,outputs_on_device=all(ttnn.is_tensor_storage_on_device(x) for x in outputs))
            assert finite and np.allclose(gradient,reference['gradient'],rtol=1e-4,atol=1e-4) and residual<1e-4,report
            report.update(state='passed',passed=True)
            print('PASS',error,residual,flush=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}')
            traceback.print_exc();raise
        finally:
            report.update(wall_seconds=time.perf_counter()-started,checked_at=now());write_json(path,report)
            if device is not None:ttnn.close_mesh_device(device)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['reference','export','run']);args=parser.parse_args()
    if args.mode=='run':run()
    else:prepare(args.mode=='export')
