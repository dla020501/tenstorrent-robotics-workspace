"""Probe whole decPLM dynamics compilation, with explicit CPU/TT ownership."""
import argparse
import fcntl
from collections import Counter
import hashlib
import os
from pathlib import Path
import site
import time
import traceback

from .storage import DATA, now, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--platform',choices=['cpu','tt'],default='cpu')
    parser.add_argument('--lower-only',action='store_true')
    parser.add_argument('--geometry',choices=['original','convex-cylinders'],default='original')
    parser.add_argument('--device-id',type=int,default=0)
    args = parser.parse_args()
    os.environ['TT_VISIBLE_DEVICES'] = str(args.device_id)
    os.environ['JAX_PLATFORMS'] = 'tt,cpu' if args.platform=='tt' else 'cpu'
    os.environ.setdefault('MUJOCO_GL','egl')
    if args.platform=='tt':
        temporary=DATA/'decplm'/f'tmp-{os.getpid()}';temporary.mkdir(parents=True,exist_ok=True)
        os.environ['TMPDIR']=str(temporary)
        site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    import jax
    import jax.numpy as jnp
    import mujoco
    from mujoco import mjx
    import numpy as np

    directory = DATA/'decplm'
    name = f'mjx-{args.platform}-'+('lower' if args.lower_only else 'step')+'-'+args.geometry
    report = {'state':'running','passed':False,'platform':args.platform,'checked_at':now(),
              'physics_device':None,'original_task_success':False,'mujoco':mujoco.__version__,
              'jax':jax.__version__,'fallback_enabled':False}
    write_json(directory/(name+'.json'),report)
    started = time.perf_counter()
    guard = None
    try:
        if args.platform=='tt':
            guard=(DATA/f'device-{args.device_id}.lock').open('w')
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        model_file = 'scene.mjb' if args.geometry=='original' else 'scene-mjx.mjb'
        m = mujoco.MjModel.from_binary_path(str(directory/model_file))
        cpu = jax.devices('cpu')[0]
        with jax.default_device(cpu):
            model = mjx.put_model(m)
            state = mjx.make_data(m)
            initial = np.load(directory/'initial.npz')
            state = state.replace(qpos=jnp.asarray(initial['qpos'],dtype=jnp.float32),
                                  qvel=jnp.asarray(initial['qvel'],dtype=jnp.float32),
                                  ctrl=jnp.asarray(initial['ctrl'],dtype=jnp.float32))
        report.update(model={'nq':m.nq,'nv':m.nv,'nbody':m.nbody,'ngeom':m.ngeom,'nu':m.nu,
                             'contacts_capacity':state.contact.dist.shape[0],
                             'constraint_capacity':state.efc_J.shape[0]},
                      model_seconds=time.perf_counter()-started)
        print('MODEL',report['model'],flush=True)
        write_json(directory/(name+'.json'),report)
        device = jax.devices(args.platform)[0]
        report['physics_device'] = str(device)
        function = jax.jit(lambda d:mjx.step(model,d),backend=args.platform)
        lowered = function.lower(state)
        hlo = lowered.as_text()
        (directory/(name+'.mlir')).write_text(hlo)
        report.update(stablehlo_bytes=len(hlo.encode()),stablehlo_sha256=hashlib.sha256(hlo.encode()).hexdigest(),
                      lowered_seconds=time.perf_counter()-started)
        print('LOWERED',len(hlo),time.perf_counter()-started,flush=True)
        write_json(directory/(name+'.json'),report)
        if not args.lower_only:
            compile_start=time.perf_counter()
            compiled=function.lower(state).compile()
            report['compile_seconds']=time.perf_counter()-compile_start
            print('COMPILED',report['compile_seconds'],flush=True)
            actual=compiled(jax.device_put(state,device))
            actual.qpos.block_until_ready()
            reference=mujoco.MjData(m)
            reference.qpos[:]=initial['qpos'];reference.qvel[:]=initial['qvel'];reference.ctrl[:]=initial['ctrl']
            mujoco.mj_step(m,reference)
            pos,vel=np.asarray(actual.qpos),np.asarray(actual.qvel)
            errors={'qpos':float(abs(pos-reference.qpos).max()),'qvel':float(abs(vel-reference.qvel).max())}
            leaves=jax.tree_util.tree_leaves(actual)
            report.update(max_errors=errors,state_finite=bool(np.isfinite(pos).all() and np.isfinite(vel).all()),
                          output_platforms=sorted({leaf.device.platform for leaf in leaves if isinstance(leaf,jax.Array)}),
                          step_time=float(actual.time))
            assert report['state_finite'],errors
            assert report['output_platforms']==[args.platform],report['output_platforms']
        report.update(passed=True,state='passed')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}')
        traceback.print_exc()
        raise
    finally:
        report.update(wall_seconds=time.perf_counter()-started,checked_at=now())
        write_json(directory/(name+'.json'),report)
        if guard is not None:
            guard.close()


if __name__=='__main__':
    main()
