"""Export Hessian/gradient and unchanged line search around a device solve."""
import fcntl,os,site
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def export():
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu')
    folder=DATA/'decplm/mujoco-adaptive/ground-newton-split-v1';path=folder/'build.json'
    if path.exists():raise FileExistsError('Preserve graph export attempt')
    audit=read_json(folder/'audit-direction.json',{})
    if not audit.get('passed') or audit.get('solves')!=32 or not closed(audit['sources_sha256']):raise ValueError('Independent physical direction audit required')
    temporary=folder/f'tmp-{os.getpid()}';temporary.mkdir();os.environ['TMPDIR']=str(temporary)
    site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    report=dict(state='initializing',passed=False,pid=os.getpid(),graphs_sha256={},native_verified=False,started_at=now());write_json(path,report)
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import jax,mujoco
            from mujoco import mjx
            from .jax_linalg import install_tt_lowerings
            from .jax_mjx_compat import install
            from .mujoco_ground_newton_split import programs
            from .mujoco_nativeccd_ground_tiled_device import checked_reference as checked
            checked();cpu=jax.devices('cpu')[0];install_tt_lowerings();install()
            with jax.default_device(cpu):model=mjx.put_model(mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb')))
            linear,advance=programs(model)
            with np.load(DATA/'decplm/mujoco-adaptive/nativeccd-ground-tiled-v1/case-0-newton-inputs.npz') as a:values=[a[str(i)].copy() for i in range(8)]
            with np.load(folder/'case-0.npz') as a:direction=a['direction'][0].astype(np.float32)
            from tt_jax import codegen_py
            for name,function,args in [('linear',linear,values),('search',advance,[direction,*values])]:
                report.update(state='exporting',program=name);write_json(path,report)
                codegen_py(function,*[jax.device_put(v,jax.devices('tt')[0]) for v in args],compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},export_path=str(folder/name/'codegen'))
                report['graphs_sha256'][name]=digest(folder/name/'codegen/graph_0/main.py')
            report.update(state='exported',passed=True,sources_sha256={str(p):digest(p) for p in (Path(__file__),folder/'reference.json',folder/'audit-direction.json',ROOT/'tt_isaac/jax_linalg.py',ROOT/'tt_isaac/jax_mjx_compat.py',ROOT/'tt_isaac/mujoco_ground_newton_split.py',ROOT/'tt_isaac/mujoco_newton_split.py')})
            write_json(folder/'export.json',report)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':export()
