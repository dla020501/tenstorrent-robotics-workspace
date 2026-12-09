"""Physical dispatcher guard probe for the UINT32 selector adapter."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,device_lock_path,write_json,now
from .decplm_parameter_world import digest


def run():
    os.environ['TT_VISIBLE_DEVICES']='0';path=DATA/'decplm/mujoco-adaptive/preconstraint-connected-v2/flag-probe.json'
    if path.exists():raise FileExistsError('Preserve flag probe')
    report=dict(passed=False,pid=os.getpid(),cases=[],sources_sha256={str(p):digest(p) for p in (Path(__file__),ROOT/'tt_isaac/mujoco_preconstraint_selector_v2.py')});device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_preconstraint_selector_v2 import DeviceContactSelector
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            selector=DeviceContactSelector(device,utils,np.zeros(12495,np.float32))
            for count in (0,64,65):
                dist=np.ones(12495,np.float32);dist[:count]=-1
                x=ttnn.from_torch(torch.from_numpy(dist),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
                with device_only(utils,allow_control_scalars=True):
                    mapping,n,flag=selector.select(x);value=utils.get_scalar_from_tensor(flag)
                assert flag.dtype==ttnn.uint32 and bool(value)==(count>64)
                np.testing.assert_array_equal(ttnn.to_torch(mapping).numpy()[:min(count,64)],np.arange(min(count,64)))
                assert int(ttnn.to_torch(n).numpy())==count
                report['cases'].append(dict(count=count,fallback=bool(value),passed=True))
            report['passed']=True
        finally:
            if device is not None:ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    print('UINT32_DISPATCHER_PROBE_PASS')


if __name__=='__main__':run()
