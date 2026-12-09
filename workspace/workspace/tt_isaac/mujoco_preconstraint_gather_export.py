"""Export compact original-equation constraint assembly; device selection follows."""
import fcntl
import os
from pathlib import Path
import site
import numpy as np
from .storage import DATA, device_lock_path, read_json, write_json, now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def directory():
    return DATA/'decplm/mujoco-adaptive/preconstraint-gather-v1'


def checked_reference():
    folder=directory(); report=read_json(folder/'gather-v2-audit.json',{})
    if not report.get('passed') or len(report.get('cases',[]))!=33 or len(report.get('boundaries',[]))!=8 or not report.get('recovery_verified') or not closed(report.get('sources_sha256')):
        raise ValueError('Current independent physical selected-input audit required')
    return report


def export():
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu')
    folder=directory(); checked_reference()
    if (folder/'build.json').exists():raise FileExistsError('Preserve export attempt')
    temporary=folder/f'tmp-{os.getpid()}';temporary.mkdir();os.environ['TMPDIR']=str(temporary)
    site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    report=dict(state='initializing',passed=False,pid=os.getpid(),native_verified=False,started_at=now())
    write_json(folder/'build.json',report)
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import jax
            from .jax_linalg import install_tt_lowerings
            from .jax_mjx_compat import install
            from .mujoco_preconstraint_gather import build
            cpu=jax.devices('cpu')[0];install_tt_lowerings();install()
            with jax.default_device(cpu):function,template,live,schema,source,reference=build()
            with np.load(folder/'case-0-inputs.npz') as a:values=[a[str(i)].copy() for i in range(14)]
            from tt_jax import codegen_py
            report.update(state='exporting');write_json(folder/'build.json',report)
            codegen_py(function,*[jax.device_put(v,jax.devices('tt')[0]) for v in values],
                compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},export_path=str(folder/'constraints/codegen'))
            report.update(state='exported',passed=True,global_input_leaves=live,argument_indices=list(range(14)),
                sources_sha256={str(p):digest(p) for p in (Path(__file__),folder/'reference.json',folder/'gather-v2-audit.json',Path(__file__).with_name('mujoco_preconstraint_gather.py'))},
                graph_sha256=digest(folder/'constraints/codegen/graph_0/main.py'))
            write_json(folder/'export.json',report)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:write_json(folder/'build.json',{**report,'checked_at':now()})


if __name__=='__main__':export()
