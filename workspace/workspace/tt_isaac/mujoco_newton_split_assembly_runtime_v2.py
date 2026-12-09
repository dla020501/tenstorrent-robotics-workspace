"""Compact Newton assembly in software FP64 on device RISC cores."""
import numpy as np
from .storage import ROOT

class DeviceNewtonFP64Linear:
 def __init__(self,device,batch_size,impratio,lanes=4):
  import torch,ttnn as tt
  self.tt,self.device,self.b,self.lanes=tt,device,batch_size,lanes
  grid=device.compute_with_storage_grid_size();assert 1<=batch_size*lanes<=grid.x*grid.y and np.isfinite(impratio) and impratio>0
  self.cores=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(batch_size*lanes)]
  def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.uint32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
  metadata=np.zeros(8,np.float64);metadata[0]=impratio;self.meta=upload(metadata.view('uint32').reshape(1,16))
  self.outputs=[upload(np.zeros(shape,np.uint32)) for shape in ((batch_size*54,128),(batch_size,128),(batch_size,512),(batch_size,128))]
  self.shared_products=upload(np.zeros((batch_size*228,128),np.uint32))
  self.shared_forces=upload(np.zeros((batch_size*lanes,512),np.uint32))
  self.grad_parts=upload(np.zeros((batch_size*lanes,128),np.uint32))
  self.reaction_parts=upload(np.zeros((batch_size*lanes,128),np.uint32))
 def __call__(self,*values):
  tt=self.tt;b=self.b;inputs=[]
  expected=((b,54),(b,54,54),(b,54),(b,64,5),(b,228,54),(b,228),(b,228))
  for value,shape,width in zip(values,expected,(64,64,64,16,64,256,256),strict=True):
   assert tuple(value.shape)==shape and value.dtype==tt.float32
   value=tt.to_layout(value,tt.ROW_MAJOR_LAYOUT)
   if len(shape)==3:value=tt.reshape(value,(shape[0]*shape[1],shape[2]))
   inputs.append(tt.pad(value,[(0,0),(0,width-shape[-1])],0.))
  tensors=[*inputs,self.meta,*self.outputs,self.shared_products,self.shared_forces,self.grad_parts,self.reaction_parts];cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in self.cores]);args=tt.RuntimeArgs()
  for i,c in enumerate(self.cores):args[c.x][c.y]=[*[t.buffer_address() for t in tensors],i//self.lanes,i%self.lanes,self.lanes]
  accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
  for phase in ('contact','rows'):
   kernel=tt.KernelDescriptor(kernel_source=str(ROOT/f'tt_isaac/kernels/mujoco_newton_split_assembly_{phase}_v2.cpp'),core_ranges=cores,compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
   cb=tt.CBDescriptor(total_size=229376,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
   tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
  merged=[self.grad_parts,self.reaction_parts,self.outputs[1],self.outputs[3]];points=self.cores[::self.lanes];cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in points]);args=tt.RuntimeArgs()
  for env,c in enumerate(points):args[c.x][c.y]=[*[t.buffer_address() for t in merged],env,self.lanes]
  kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_newton_split_assembly_merge_v2.cpp'),core_ranges=cores,compile_time_args=[v for t in merged for v in tt.TensorAccessorArgs(t).get_compile_time_args()],runtime_args=args,config=tt.ReaderConfigDescriptor())
  cb=tt.CBDescriptor(total_size=8192,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=8192)])
  tt.generic_op(merged,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
  return self.outputs
