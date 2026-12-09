"""Isolate product versus accumulation errors using exactly represented BF16."""
import fcntl
from pathlib import Path
import numpy as np
from .storage import DATA,write_json,device_lock_path,now
from .decplm_parameter_world import digest


def main():
    import torch,ttnn as tt
    from .mujoco_compensated_matmul import config
    folder=DATA/'decplm/mujoco-adaptive/compensated-matmul-v1';path=folder/'precision-probe-signed.json'
    if path.exists():raise FileExistsError('Preserve precision probe')
    left=np.zeros((128,32),np.float32);left[:,0]=1+np.arange(128,dtype=np.float32)/128;left[1::2,0]*=-1;left[:,0]*=np.exp2(np.arange(128)%25-12);right=left.T.copy();expected=left.astype('float64')@right.astype('float64');saved=dict(left=left,right=right,expected=expected);rows=[]
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768)
        try:
            for fidelity in ('LoFi','HiFi2','HiFi3','HiFi4'):
                for dtype in ('bfloat16','float32'):
                    tensors=[tt.from_torch(torch.from_numpy(x),dtype=getattr(tt,dtype),layout=tt.TILE_LAYOUT,device=device) for x in (left,right)]
                    cfg=tt.WormholeComputeKernelConfig(math_fidelity=getattr(tt.MathFidelity,fidelity),math_approx_mode=False,fp32_dest_acc_en=True,packer_l1_acc=False)
                    out=tt.matmul(*tensors,dtype=tt.float32,compute_kernel_config=cfg);actual=tt.to_torch(out).numpy().copy();name=f'{fidelity}_{dtype}';saved[name]=actual
                    rows.append(dict(name=name,maximum_absolute_error=float(abs(actual-expected).max()),different=int(np.count_nonzero(actual!=expected))));print(rows[-1],flush=True)
            np.savez_compressed(folder/'precision-probe-signed.npz',**saved)
            write_json(path,dict(passed=True,records=rows,sources_sha256={str(Path(__file__)):digest(__file__),str(folder/'precision-probe-signed.npz'):digest(folder/'precision-probe-signed.npz')},physics_verified=False,checked_at=now()))
        finally:tt.close_mesh_device(device)


if __name__=='__main__':main()
