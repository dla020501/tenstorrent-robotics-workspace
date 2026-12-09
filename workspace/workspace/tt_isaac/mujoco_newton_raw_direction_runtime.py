"""Device FP64 Cholesky with FP64 matrix, gradient, and direction transport."""
from .storage import ROOT

class DeviceRawNewtonDirection:
 def __init__(self,device,batch_size,lanes=4):
  import torch,ttnn as tt
  self.tt,self.device,self.b,self.lanes=tt,device,batch_size,lanes
  grid=device.compute_with_storage_grid_size();assert 1<=batch_size*lanes<=grid.x*grid.y
  self.cores=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(batch_size*lanes)]
  self.output=tt.from_torch(torch.zeros((batch_size,64)),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
  self.raw=tt.from_torch(torch.zeros((batch_size,128),dtype=torch.uint32),dtype=tt.uint32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
 def __call__(self,matrix,gradient):
  tt=self.tt;b=self.b
  assert tuple(matrix.shape)==(b*54,128) and tuple(gradient.shape)==(b,128) and matrix.dtype==gradient.dtype==tt.uint32
  tensors=[matrix,gradient,self.output,self.raw];cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in self.cores]);args=tt.RuntimeArgs()
  for i,c in enumerate(self.cores):
   env,lane=divmod(i,self.lanes);peers=[self.device.worker_core_from_logical_core(v) for v in self.cores[env*self.lanes:(env+1)*self.lanes]]
   args[c.x][c.y]=[*[t.buffer_address() for t in tensors],env,lane,self.lanes,*[v for p in peers for v in (p.x,p.y)]]
  accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
  kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_newton_raw_direction_reader.cpp'),core_ranges=cores,compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
  cb=tt.CBDescriptor(total_size=131072,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
  tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[tt.SemaphoreDescriptor(id=i,core_ranges=cores,initial_value=0) for i in range(3)]))
  return self.raw
