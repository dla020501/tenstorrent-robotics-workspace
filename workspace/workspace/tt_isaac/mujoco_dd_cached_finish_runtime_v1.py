"""Reuse audited FP64 finish and sticky stopping after native DD selection."""
from .storage import ROOT
from .mujoco_newton_fp64_parallel_search_runtime_v4 import DeviceNewtonFP64Search
class Finish(DeviceNewtonFP64Search):
 def __init__(self,device,batch_size,metadata):
  super().__init__(device,batch_size,metadata)
  import torch
  tt=self.tt
  self.row_terms=tt.from_torch(torch.zeros((batch_size*4,192),dtype=torch.uint32),dtype=tt.uint32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
 def prepare_finish_inputs(self,values,free):
  tt=self.tt;b=self.b;prepared=[]
  expected=((b,54),(b,54,54),(b,54),(b,64,5),(b,228,54),(b,228),(b,228),(b,54))
  for value,shape,width in zip([*values,free],expected,(64,64,64,16,64,256,256,64),strict=True):
   assert tuple(value.shape)==shape and value.dtype==tt.float32
   value=tt.to_layout(value,tt.ROW_MAJOR_LAYOUT)
   if len(shape)==3:value=tt.reshape(value,(shape[0]*shape[1],shape[2]))
   prepared.append(tt.pad(value,[(0,0),(0,width-shape[-1])],0.))
  if not hasattr(self,'finish_inputs'):self.finish_inputs=prepared
  else:
   for src,dst in zip(prepared,self.finish_inputs,strict=True):tt.copy(src,dst)
 def __call__(self,values,free,direction,selected):
  tt=self.tt;b=self.b;inputs=[tt.pad(values[0],[(0,0),(0,10)],0.),*self.finish_inputs[1:]]
  assert tuple(direction.shape)==(b,128) and direction.dtype==tt.uint32
  assert tuple(selected.shape)==(b,8) and selected.dtype==tt.float32 and selected.layout==tt.ROW_MAJOR_LAYOUT
  cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in self.cores]);args=tt.RuntimeArgs();conversion=[selected,self.partials]
  for env,c in enumerate(self.cores):args[c.x][c.y]=[t.buffer_address() for t in conversion]+[env]
  kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_dd_selected_partials_reader.cpp'),core_ranges=cores,compile_time_args=[v for t in conversion for v in tt.TensorAccessorArgs(t).get_compile_time_args()],runtime_args=args,config=tt.ReaderConfigDescriptor())
  cb=tt.CBDescriptor(total_size=4096,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
  tt.generic_op(conversion,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
  tensors=[*inputs,direction,self.meta,*self.outputs,self.partials,self.row_terms]
  accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
  for phase,points in (('contact',self.cores),('rows',self.partial_cores),('reduce',self.cores)):
   cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in points]);args=tt.RuntimeArgs()
   for i,c in enumerate(points):args[c.x][c.y]=[*[t.buffer_address() for t in tensors],i//4 if phase=='rows' else i,i%4 if phase=='rows' else 0]
   kernel=tt.KernelDescriptor(kernel_source=str(ROOT/f'tt_isaac/kernels/mujoco_dd_parallel_finish_{phase}_v2.cpp'),core_ranges=cores,compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
   cb=tt.CBDescriptor(total_size=131072,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
   tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
  return self.outputs
