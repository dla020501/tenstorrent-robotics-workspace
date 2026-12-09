"""Run exported decPLM TT-NN programs against the installed TT-NN runtime."""
import fcntl
import argparse
import importlib.util
import importlib.metadata
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from .storage import DATA,now,write_json, device_lock_path
from .generated_runtime import initialize_constants,device_only


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--component',choices=['kinematics','dynamics'],default='kinematics')
    args=parser.parse_args()
    os.environ['TT_VISIBLE_DEVICES']='0'
    import torch
    torch.set_num_threads(1)
    import ttnn
    import mujoco
    graph=DATA/'decplm'/f'{args.component}-codegen'/'graph_0'
    sys.path.insert(0,str(graph))
    import utils
    spec=importlib.util.spec_from_file_location(f'decplm_{args.component}_generated',graph/'main.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    report={'passed':False,'state':'running','component':args.component+'_codegen','runtime':importlib.metadata.version('ttnn'),
            'task_success':False,'cases':[],'checked_at':now()}
    path=DATA/'decplm'/f'component-{args.component}-metal.json';write_json(path,report)
    started=time.perf_counter();device=None
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            m=mujoco.MjModel.from_binary_path(str(DATA/'decplm'/'scene-mjx.mjb'))
            initial=np.load(DATA/'decplm'/'initial.npz')
            # Initialize structural constants before auditing state-dependent work.
            initialize_constants(module,utils)
            print('CONSTANTS_READY',time.perf_counter()-started,flush=True)
            for case in range(3):
                q=initial['qpos'].astype('float32').copy()
                if case:q[m.jnt_qposadr[m.jnt_type==3]]+=np.random.default_rng(case).uniform(-.05,.05,m.njnt-3)
                ref=mujoco.MjData(m);ref.qpos[:]=q;ref.qvel[:]=initial['qvel'].astype('float32');ref.ctrl[:]=initial['ctrl'].astype('float32')
                mujoco.mj_forward(m,ref)
                host_inputs=[q] if args.component=='kinematics' else [q,initial['qvel'].astype('float32'),initial['ctrl'].astype('float32')]
                values=[ttnn.from_torch(torch.from_numpy(x),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for x in host_inputs]
                with device_only(utils):
                    outputs=module._main(values)
                actual=[ttnn.to_torch(x).numpy() for x in outputs]
                expected=[ref.xpos,ref.xquat,ref.geom_xpos,ref.geom_xmat.reshape(-1,3,3)] if args.component=='kinematics' else [ref.qacc_smooth,ref.qfrc_bias,ref.qfrc_actuator]
                finite=all(np.isfinite(a).all() for a in actual)
                errors=[float(abs(a-b).max()) if np.isfinite(a).all() else None for a,b in zip(actual,expected)]
                report['cases'].append({'case':case,'max_errors':errors,'outputs_on_device':all(ttnn.is_tensor_storage_on_device(x) for x in outputs),
                                        'finite':finite,'dynamic_cpu_readback_or_hoisting_blocked':True})
                np.savez(path.with_name(path.stem+f'-case{case}.npz'),**{f'actual_{i}':x for i,x in enumerate(actual)},**{f'reference_{i}':x for i,x in enumerate(expected)})
                print('CASE',case,errors,flush=True)
                write_json(path,report)
                for x in outputs:ttnn.deallocate(x)
                assert finite,'Non-finite NPU output; no valid physics result'
                if args.component=='kinematics':assert max(errors)<1e-4,errors
                else:
                    matrix=np.zeros((m.nv,m.nv));mujoco.mj_fullM(m,matrix,ref.qM)
                    residual=float(np.linalg.norm(matrix@actual[0]-ref.qfrc_smooth)/max(np.linalg.norm(ref.qfrc_smooth),1))
                    report['cases'][-1]['relative_force_residual']=residual
                    assert residual<1e-4 and max(errors[1:])<1e-4,(errors,residual)
                    assert np.allclose(actual[0],expected[0],rtol=1e-4,atol=1e-2),errors
            report.update(state='passed',passed=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}')
            traceback.print_exc();raise
        finally:
            report.update(wall_seconds=time.perf_counter()-started,checked_at=now());write_json(path,report)
            if device is not None:ttnn.close_mesh_device(device)


if __name__=='__main__':main()
