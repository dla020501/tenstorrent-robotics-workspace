"""Export batch Newton equations and sticky per-environment convergence."""
import fcntl,os,site
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def export():
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu')
    folder=DATA/'decplm/mujoco-adaptive/batch16-newton-v1';path=folder/'build.json'
    if path.exists():raise FileExistsError('Preserve batch Newton export')
    r=read_json(folder/'reference.json');a=read_json(DATA/'decplm/mujoco-adaptive/batch-newton-direction-v1/audit.json')
    assert r['passed'] and len(r['batches'])==3 and closed(r['sources_sha256']) and closed({str(folder/k):v for k,v in r['outputs_sha256'].items()}) and a['passed'] and closed(a['sources_sha256'])
    temporary=folder/f'tmp-{os.getpid()}';temporary.mkdir();os.environ['TMPDIR']=str(temporary);site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    report=dict(state='initializing',passed=False,pid=os.getpid(),graphs_sha256={},native_verified=False,started_at=now());write_json(path,report)
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import jax,mujoco
            from mujoco import mjx
            from .jax_linalg import install_tt_lowerings
            from .jax_mjx_compat import install
            from .mujoco_batch16_newton import programs
            cpu=jax.devices('cpu')[0];install_tt_lowerings();install()
            with jax.default_device(cpu):model=mjx.put_model(mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb')))
            linear,search=programs(model)
            with np.load(folder/'batch-0.npz') as a:values=[a[str(k)].copy() for k in range(8)]
            previous=[np.zeros((16,228),np.float32),np.zeros((16,54),np.float32),np.zeros(16,np.uint32),np.zeros(16,np.float32),np.zeros(16,np.float32)]
            from tt_jax import codegen_py
            for name,fn,args in [('linear',linear,values),('search',search,[np.zeros((16,54),np.float32),*values,*previous])]:
                report.update(state='exporting',program=name);write_json(path,report)
                codegen_py(fn,*[jax.device_put(v,jax.devices('tt')[0]) for v in args],compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},export_path=str(folder/name/'codegen'))
                report['graphs_sha256'][name]=digest(folder/name/'codegen/graph_0/main.py')
            report.update(state='exported',passed=True,sources_sha256={str(p):digest(p) for p in (Path(__file__),ROOT/'tt_isaac/mujoco_batch_newton.py',folder/'reference.json',DATA/'decplm/mujoco-adaptive/batch-newton-direction-v1/audit.json',ROOT/'tt_isaac/jax_linalg.py',ROOT/'tt_isaac/jax_mjx_compat.py')})
            write_json(folder/'export.json',report)
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':export()
