"""Locate precision loss without feeding host diagnostics into device physics."""
import os,sys,fcntl
from pathlib import Path
import numpy as np
from .storage import DATA,ROOT,write_json,now,device_lock_path
from .decplm_parameter_world import digest


def main():
    root=DATA/'decplm/mujoco-adaptive';folder=root/'compensated-matmul-v1';path=folder/'diagnostic.json'
    if path.exists():raise FileExistsError('Preserve matrix precision diagnostic')
    import torch,ttnn as tt
    from .mujoco_compensated_matmul import plain
    torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
    report=dict(passed=False,records=[],physics_verified=False,sources_sha256={str(p):digest(p) for p in (Path(__file__),ROOT/'tt_isaac/mujoco_compensated_matmul.py')})
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768)
        utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
        try:
            for name in ('mass_acc','jac_acc','reaction','weighted_gram'):
                source=folder/f'0-{name}.npz';report['sources_sha256'][str(source)]=digest(source)
                with np.load(source) as a:left=a['left'].copy();right=a['right'].copy()
                parts=[];saved={};reconstruction=[]
                for label,x in [('left',left),('right',right)]:
                    tensor=tt.from_torch(torch.from_numpy(x),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device);group=[]
                    for i in range(3):
                        part=tt.typecast(tensor,tt.bfloat16);group.append(part);back=tt.typecast(part,tt.float32)
                        saved[f'{label}_{i}']=tt.to_torch(part).float().numpy().copy();saved[f'{label}_back_{i}']=tt.to_torch(back).numpy().copy()
                        tensor=tt.subtract(tensor,back,dtype=tt.float32)
                    parts.append(group);reconstruction.append(float(np.max(np.abs(sum(saved[f'{label}_{i}'].astype('float64') for i in range(3))-x))))
                errors=[]
                for i,j in ((2,0),(1,1),(0,2),(1,0),(0,1),(0,0)):
                    out=plain(parts[0][i],parts[1][j]);value=tt.to_torch(out).numpy().copy();saved[f'product_{i}_{j}']=value
                    expected=saved[f'left_{i}'].astype('float64')@saved[f'right_{j}'].astype('float64');scale=np.abs(saved[f'left_{i}'].astype('float64'))@np.abs(saved[f'right_{j}'].astype('float64'))
                    errors.append(dict(i=i,j=j,dtype=str(out.dtype),maximum_absolute_error=float(abs(value-expected).max()),maximum_scaled_error=float((abs(value-expected)/np.maximum(scale,1e-30)).max())))
                file=f'diagnostic-{name}.npz';np.savez_compressed(folder/file,**saved);report['records'].append(dict(product=name,reconstruction_error=reconstruction,errors=errors,file=file,sha256=digest(folder/file)));print(name,reconstruction,errors,flush=True)
            report['passed']=True
        finally:tt.close_mesh_device(device);write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':main()
