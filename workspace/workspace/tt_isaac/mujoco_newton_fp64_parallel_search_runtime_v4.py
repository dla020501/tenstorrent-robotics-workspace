"""FP64 line search on device RISC; persistent output and sticky stop flags."""
import numpy as np
from .storage import ROOT

class DeviceNewtonFP64Search:
 def __init__(self,device,batch_size,metadata):
  import torch,ttnn as tt
  self.tt,self.device,self.b=tt,device,batch_size;grid=device.compute_with_storage_grid_size();assert 1<=batch_size*4<=grid.x*grid.y
  metadata=np.asarray(metadata,np.float64);assert metadata.shape==(8,) and np.isfinite(metadata).all() and np.all(metadata[:3]>0) and 0<=metadata[3]<=100 and int(metadata[3])==metadata[3]
  self.cores=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(batch_size)]
  def upload(x,dtype):return tt.from_torch(torch.from_numpy(x.copy()),dtype=dtype,layout=tt.ROW_MAJOR_LAYOUT,device=device)
  self.meta=upload(metadata.view('uint32').reshape(1,16),tt.uint32)
  self.raw=upload(np.zeros((batch_size,800),np.uint32),tt.uint32)
  self.acc=upload(np.zeros((batch_size,64),np.float32),tt.float32);self.force=upload(np.zeros((batch_size,256),np.float32),tt.float32);self.reaction=upload(np.zeros((batch_size,64),np.float32),tt.float32)
  self.flags=upload(np.zeros((batch_size,16),np.uint32),tt.uint32);self.zero_flags=tt.clone(self.flags)
  self.partials=upload(np.zeros((batch_size*4,32),np.uint32),tt.uint32)
  self.outputs=[self.raw,self.acc,self.force,self.reaction,self.flags]
  self.partial_cores=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(batch_size*4)]
 def reset(self):self.tt.copy(self.zero_flags,self.flags)
 def __call__(self,values,free,direction):
  tt=self.tt;b=self.b;inputs=[]
  expected=((b,54),(b,54,54),(b,54),(b,64,5),(b,228,54),(b,228),(b,228),(b,54))
  for value,shape,width in zip([*values,free],expected,(64,64,64,16,64,256,256,64),strict=True):
   assert tuple(value.shape)==shape and value.dtype==tt.float32
   value=tt.to_layout(value,tt.ROW_MAJOR_LAYOUT)
   if len(shape)==3:value=tt.reshape(value,(shape[0]*shape[1],shape[2]))
   inputs.append(tt.pad(value,[(0,0),(0,width-shape[-1])],0.))
  assert tuple(direction.shape)==(b,128) and direction.dtype==tt.uint32
  tensors=[*inputs,direction,self.meta,*self.outputs,self.partials]
  accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
  for phase,points in (('partial',self.partial_cores),('finish_v2',self.cores)):
   cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in points]);args=tt.RuntimeArgs()
   for i,c in enumerate(points):args[c.x][c.y]=[*[t.buffer_address() for t in tensors],i//4 if phase=='partial' else i,i%4 if phase=='partial' else 0]
   kernel=tt.KernelDescriptor(kernel_source=str(ROOT/f'tt_isaac/kernels/mujoco_newton_fp64_parallel_search_{phase}_cached.cpp'),core_ranges=cores,compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
   cb=tt.CBDescriptor(total_size=131072,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
   tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
  return self.outputs
