"""Record which logical columns feed each SFPU source register."""
import fcntl
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,write_json,device_lock_path,now
from .decplm_parameter_world import digest


def main():
    import torch,ttnn as tt
    from .mujoco_exact_sfpu_reduce_probe_runtime import exact_reduce
    folder=DATA/'decplm/mujoco-adaptive/exact-sfpu-reduce-v1';path=folder/'register-probe.json'
    if path.exists():raise FileExistsError('Preserve SFPU mapping diagnostic')
    sources={str(p):digest(p) for p in (Path(__file__),ROOT/'tt_isaac/mujoco_exact_sfpu_reduce_probe_runtime.py',ROOT/'tt_isaac/kernels/mujoco_exact_sfpu_reduce_probe_compute.cpp',ROOT/'tt_isaac/kernels/mujoco_exact_sfpu_reduce_reader.cpp',ROOT/'tt_isaac/kernels/mujoco_exact_sfpu_reduce_writer.cpp')}
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768)
        try:
            value=tt.from_torch(torch.eye(32,dtype=torch.float32),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device);records=[];saved={}
            for selected in range(4):
                output=tt.to_torch(exact_reduce(value,selected)).numpy().copy();assert np.isin(output,[0.,1.]).all();saved[str(selected)]=output;columns=np.flatnonzero(output[:,0]).tolist();records.append(dict(register=selected,columns=columns));print(selected,columns,flush=True)
            np.savez_compressed(folder/'register-probe.npz',**saved);sources[str(folder/'register-probe.npz')]=digest(folder/'register-probe.npz');write_json(path,dict(passed=True,sources_sha256=sources,records=records,physics_verified=False,checked_at=now()))
        finally:tt.close_mesh_device(device)


if __name__=='__main__':main()
