"""Test layout, padding, accumulator configuration on recorded BF16 operands."""
import fcntl
from pathlib import Path
import numpy as np
from .storage import DATA,write_json,device_lock_path,now
from .decplm_parameter_world import digest


def main():
    import torch,ttnn as tt
    folder=DATA/'decplm/mujoco-adaptive/compensated-matmul-v1';path=folder/'accumulation-probe.json';source=folder/'diagnostic-weighted_gram.npz'
    if path.exists():raise FileExistsError('Preserve accumulation probe')
    with np.load(source) as a:left=a['left_0'].copy();right=a['right_0'].copy()
    expected=left.astype('float64')@right.astype('float64');scale=abs(left.astype('float64'))@abs(right.astype('float64'));saved=dict(expected=expected,scale=scale);rows=[]
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768)
        try:
            for batch in (False,True):
                for pad in (False,True):
                    for packer in (False,True):
                        for sync in (False,True):
                            l=left if batch else left[0];r=right if batch else right[0]
                            if pad:
                                lp=[(0,0)]*l.ndim;rp=[(0,0)]*r.ndim;lp[-1]=(0,28);rp[-2]=(0,28);l=np.pad(l,lp);r=np.pad(r,rp)
                            tensors=[tt.from_torch(torch.from_numpy(x),dtype=tt.bfloat16,layout=tt.TILE_LAYOUT,device=device) for x in (l,r)]
                            cfg=tt.WormholeComputeKernelConfig(math_fidelity=tt.MathFidelity.HiFi4,math_approx_mode=False,fp32_dest_acc_en=True,packer_l1_acc=packer,dst_full_sync_en=sync)
                            actual=tt.to_torch(tt.matmul(*tensors,dtype=tt.float32,compute_kernel_config=cfg)).numpy().copy();ref=expected if batch else expected[0];den=scale if batch else scale[0];name=f'batch{batch}-pad{pad}-packer{packer}-sync{sync}';saved[name]=actual
                            rows.append(dict(name=name,maximum_absolute_error=float(abs(actual-ref).max()),maximum_scaled_error=float((abs(actual-ref)/np.maximum(den,1e-30)).max())));print(rows[-1],flush=True)
            np.savez_compressed(folder/'accumulation-probe.npz',**saved);write_json(path,dict(passed=True,records=rows,sources_sha256={str(p):digest(p) for p in (Path(__file__),source,folder/'accumulation-probe.npz')},physics_verified=False,checked_at=now()))
        finally:tt.close_mesh_device(device)


if __name__=='__main__':main()
