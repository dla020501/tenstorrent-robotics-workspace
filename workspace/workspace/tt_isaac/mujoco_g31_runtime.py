"""Bound g31 scratch storage without changing SAT equations or model vertices."""
import argparse
import fcntl
import os
from pathlib import Path
import sys

import numpy as np

from .storage import DATA,ROOT,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .decplm_world import Program
from .mujoco_g31 import checked_reference,checked_export,directory as graph_directory,sources


def directory():return DATA/'decplm/mujoco-adaptive/g31-rowmajor-v1'


def runtime_sources():
    files=[Path(__file__),ROOT/'tt_isaac/large_repeat_runtime.py']
    return {str(p):digest(p) for p in files}


class G31Program(Program):
    def __init__(self,utils):
        checked_export()
        super().__init__(graph_directory()/'codegen/graph_0',utils,retain_activations=False)
        from .large_repeat_runtime import install
        install(self.module)

    def capture(self):
        # This large narrowphase executes eagerly with fixed native slots.
        # Preserve allocation tracking on every other captured scene program.
        return None


def native():
    e=checked_export();reference=checked_reference();folder=directory();folder.mkdir(parents=True,exist_ok=True)
    path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve g31 row-major native proof')
    os.environ['TT_VISIBLE_DEVICES']='0';device=None
    report=dict(state='initializing',passed=False,pid=os.getpid(),cases=[],sources_sha256=sources(),runtime_sources_sha256=runtime_sources(),
        export_sha256=digest(graph_directory()/'export.json'),graph_sha256=e['graph_sha256'],physics_cpu_fallback=False,task_success=False)
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn
            torch.set_num_threads(1)
            from .generated_runtime import device_only
            sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            program=G31Program(utils)
            for row in reference['cases']:
                with np.load(graph_directory()/row['input_file']) as a:values=[ttnn.from_torch(torch.from_numpy(a[n].copy()),dtype=ttnn.float32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for n in ('position','rotation')]
                print('G31_ROWMAJOR_BEGIN',row['case'],flush=True)
                with device_only(utils):outputs=program(values)
                actual={str(i):ttnn.to_torch(value).numpy().copy() for i,value in enumerate(outputs)}
                file=folder/f"actual-{row['case']}.npz";np.savez(file,**actual);errors={}
                with np.load(graph_directory()/row['output_file']) as a:
                    for i in range(3):
                        key=str(i);errors[key]=float(abs(actual[key]-a[key]).max())
                        np.testing.assert_allclose(actual[key],a[key],rtol=1e-4,atol=3e-5)
                item=dict(case=row['case'],passed=True,errors=errors,file=file.name,sha256=digest(file))
                report['cases'].append(item);report['state']='running';write_json(path,report);print('G31_ROWMAJOR_NATIVE',item,flush=True)
            report.update(state='checked',passed=True,large_repeat_calls=program.module.ttnn.large_repeat_calls)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report


def checked_native():
    checked_export();folder=directory();n=read_json(folder/'native.json',{})
    if not n.get('passed') or n.get('sources_sha256')!=sources() or n.get('runtime_sources_sha256')!=runtime_sources() \
            or n.get('export_sha256')!=digest(graph_directory()/'export.json') or len(n.get('cases',[]))!=11 \
            or {r.get('case') for r in n['cases']}!=set(range(11)) or n.get('large_repeat_calls') is None:
        raise ValueError('Require complete actual memory-safe g31 native proof')
    for row in n['cases']:
        if not row.get('passed') or digest(folder/row['file'])!=row['sha256']:raise ValueError('Native g31 row-major output changed')
    return folder,n


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['native']);p.parse_args();native()
