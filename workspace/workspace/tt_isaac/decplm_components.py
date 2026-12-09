"""Compile actual decPLM articulated-system components without changing its model."""
import argparse
import fcntl
import os
import site
import time
import traceback

from .storage import DATA,now,write_json, device_lock_path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--component',choices=['kinematics','dynamics','linalg'],default='kinematics')
    parser.add_argument('--platform',choices=['cpu','tt'],default='tt')
    parser.add_argument('--codegen-only',action='store_true')
    args=parser.parse_args()
    os.environ['TT_VISIBLE_DEVICES']='0';os.environ['JAX_PLATFORMS']='tt,cpu' if args.platform=='tt' else 'cpu'
    if args.platform=='tt':
        temporary=DATA/'decplm'/f'tmp-{os.getpid()}';temporary.mkdir(parents=True,exist_ok=True)
        os.environ['TMPDIR']=str(temporary)
        site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    import jax
    import jax.numpy as jnp
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import smooth,forward
    import numpy as np
    from .jax_linalg import install_tt_lowerings,cholesky,triangular_solve

    path=DATA/'decplm'/f'component-{args.component}-{args.platform}.json'
    report={'passed':False,'state':'running','component':args.component,'platform':args.platform,
            'task_success':False,'checked_at':now(),'pid':os.getpid(),'cases':[]}
    write_json(path,report);started=time.perf_counter();guard=None
    try:
        if args.platform=='tt':
            guard=device_lock_path().open('w');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cpu=jax.devices('cpu')[0];device=jax.devices(args.platform)[0]
        if args.platform=='tt':
            install_tt_lowerings()
            from .jax_mjx_compat import install
            install()
        options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'} if args.platform=='tt' else None
        if args.component=='linalg':
            rng=np.random.default_rng(3)
            for n in (3,18,54):
                x=rng.normal(size=(n,n)).astype('float32');a=x@x.T+np.eye(n,dtype='float32')*2
                b=rng.normal(size=(n,1)).astype('float32')
                fn=jax.jit(lambda a,b:jax.scipy.linalg.cho_solve((jnp.linalg.cholesky(a),True),b),backend=args.platform,compiler_options=options)
                answer=fn(jax.device_put(a,device),jax.device_put(b,device));answer.block_until_ready()
                error=float(abs(a@np.asarray(answer)-b).max())
                report['cases'].append({'n':n,'max_residual':error,'device':str(answer.device)})
                assert error<1e-4,error
        else:
            m=mujoco.MjModel.from_binary_path(str(DATA/'decplm'/'scene-mjx.mjb'))
            initial=np.load(DATA/'decplm'/'initial.npz')
            with jax.default_device(cpu):model=mjx.put_model(m);template=mjx.make_data(m)
            def kinematics(q):
                state=smooth.kinematics(model,template.replace(qpos=q))
                return state.xpos,state.xquat,state.geom_xpos,state.geom_xmat
            def dynamics(q,v,u):
                d=template.replace(qpos=q,qvel=v,ctrl=u)
                for function in (smooth.kinematics,smooth.com_pos,smooth.crb,smooth.factor_m,
                                 smooth.transmission,forward.fwd_velocity,forward.fwd_actuation,
                                 forward.fwd_acceleration):d=function(model,d)
                return d.qacc_smooth,d.qfrc_bias,d.qfrc_actuator
            function=kinematics if args.component=='kinematics' else dynamics
            compiled=jax.jit(function,backend=args.platform,compiler_options=options)
            data=mujoco.MjData(m)
            for case in range(3):
                q=initial['qpos'].astype('float32').copy()
                if case:q[m.jnt_qposadr[m.jnt_type==3]]+=np.random.default_rng(case).uniform(-.05,.05,m.njnt-3)
                data.qpos[:]=q;data.qvel[:]=initial['qvel'].astype('float32');data.ctrl[:]=initial['ctrl'].astype('float32')
                mujoco.mj_forward(m,data)
                if args.component=='kinematics':
                    inputs=[q];expected=[data.xpos,data.xquat,data.geom_xpos,data.geom_xmat.reshape(-1,3,3)]
                else:
                    inputs=[q,initial['qvel'].astype('float32'),initial['ctrl'].astype('float32')]
                    expected=[data.qacc_smooth,data.qfrc_bias,data.qfrc_actuator]
                device_inputs=[jax.device_put(value,device) for value in inputs]
                if case==0:(path.with_suffix('.mlir')).write_text(compiled.lower(*device_inputs).as_text())
                if args.codegen_only:
                    from tt_jax import codegen_py
                    codegen_py(function,*device_inputs,compiler_options=options,
                               export_path=str(DATA/'decplm'/f'{args.component}-codegen'))
                    report.update(state='exported',passed=False,scope='Code export only; not physical execution')
                    return
                outputs=compiled(*device_inputs);outputs[0].block_until_ready()
                errors=[float(abs(np.asarray(a)-b).max()) for a,b in zip(outputs,expected)]
                devices=sorted({x.device.platform for x in outputs})
                report['cases'].append({'case':case,'max_errors':errors,'output_platforms':devices})
                if args.component=='kinematics':
                    np.savez(path.with_name(path.stem+f'-case{case}.npz'),
                             actual_position=np.asarray(outputs[0]),reference_position=expected[0],
                             actual_quaternion=np.asarray(outputs[1]),reference_quaternion=expected[1])
                write_json(path,report);print('CASE',case,errors,devices,flush=True)
                assert devices==[args.platform],devices
                if args.component=='kinematics':
                    assert max(errors)<1e-4,errors
                else:
                    matrix=np.zeros((m.nv,m.nv));mujoco.mj_fullM(m,matrix,data.qM)
                    residual=float(np.linalg.norm(matrix@np.asarray(outputs[0])-data.qfrc_smooth)/max(np.linalg.norm(data.qfrc_smooth),1))
                    report['cases'][-1]['relative_force_residual']=residual
                    assert residual<1e-4 and max(errors[1:])<1e-4,(errors,residual)
                    assert np.allclose(np.asarray(outputs[0]),expected[0],rtol=1e-4,atol=1e-2),errors
        report.update(passed=True,state='passed')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}')
        traceback.print_exc();raise
    finally:
        report.update(checked_at=now(),wall_seconds=time.perf_counter()-started)
        write_json(path,report)
        if guard is not None:guard.close()


if __name__=='__main__':main()
