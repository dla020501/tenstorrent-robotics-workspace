"""Test fused sqrt/divide semantics against original TTNN operators."""
import os,fcntl
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 root=DATA/'decplm/mujoco-adaptive';folder=root/'mass-column-probe-v2';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 p=root/'factor-m-fixtures-v1/reference.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);sources={**proof['sources_sha256'],str(p):digest(p),str(Path(__file__)):digest(__file__)}
 for name in ('reader','writer','compute'):
  p=ROOT/f'tt_isaac/kernels/mujoco_mass_column_probe_{name}_v2.cpp';sources[str(p)]=digest(p)
 matrices=[]
 for row in proof['records']:
  with np.load(root/'factor-m-fixtures-v1'/row['file']) as z:matrices.extend(z['mass'])
 cases=[]
 for offset in range(0,len(matrices),32):
  m=np.stack(matrices[offset:offset+32]);cases.append((m[:,:32,0].copy(),np.broadcast_to(m[:,0,0,None],(32,32)).copy()))
 rng=np.random.default_rng(7651);cases.append((rng.normal(size=(32,32)).astype(np.float32),np.exp(rng.uniform(-20,20,(32,32))).astype(np.float32)))
 device=None;report=dict(passed=False,sources_sha256=sources,records=[])
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   torch.set_num_threads(1);device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768)
   core=tt.CoreCoord(0,0);cores=tt.CoreRangeSet([tt.CoreRange(core,core)])
   def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device)
   for index,(x,d) in enumerate(cases):
    inputs=[upload(x),upload(d)];out=tt.empty((32,32),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device)
    expected=tt.divide(inputs[0],tt.sqrt(inputs[1],fast_and_approximate_mode=False),dtype=tt.float32)
    ra,wa=tt.RuntimeArgs(),tt.RuntimeArgs();ra[0][0]=[t.buffer_address() for t in inputs];wa[0][0]=[out.buffer_address()]
    cfg=tt.ComputeConfigDescriptor(fp32_dest_acc_en=True,math_approx_mode=False,dst_full_sync_en=True);cfg.unpack_to_dest_mode=[tt.UnpackToDestMode.UnpackToDestFp32 if i<32 else tt.UnpackToDestMode.Default for i in range(64)]
    access=lambda tensors:[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
    kernels=[]
    for name,args,cts,config in [('reader',ra,access(inputs),tt.ReaderConfigDescriptor()),('writer',wa,access([out]),tt.WriterConfigDescriptor()),('compute',None,[],cfg)]:
     kw=dict(kernel_source=str(ROOT/f'tt_isaac/kernels/mujoco_mass_column_probe_{name}_v2.cpp'),core_ranges=cores,compile_time_args=cts,config=config)
     if args is not None:kw['runtime_args']=args
     kernels.append(tt.KernelDescriptor(**kw))
    cbs=[tt.CBDescriptor(total_size=4096,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=i,data_format=tt.float32,page_size=4096)]) for i in (0,1,2)]
    tt.generic_op([*inputs,out],tt.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[]))
    a=tt.to_torch(out).numpy().copy();b=tt.to_torch(expected).numpy().copy();same=a.tobytes()==b.tobytes();np.savez_compressed(folder/f'case-{index}.npz',actual=a,expected=b,numerator=x,diagonal=d)
    report['records'].append(dict(case=index,bit_exact=same,max_error=float(abs(a-b).max()),mismatch_count=int(np.count_nonzero(a.view('uint32')!=b.view('uint32')))))
   report['passed']=all(r['bit_exact'] for r in report['records']);print('MASS_COLUMN_PROBE',report['passed'],report['records'])
  except BaseException as e:report['error']=repr(e);raise
  finally:
   if device is not None:tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now(),'scope':'Fused single-tile sqrt/divide parity probe only; no complete mass factor or world proof.'})
if __name__=='__main__':main()
