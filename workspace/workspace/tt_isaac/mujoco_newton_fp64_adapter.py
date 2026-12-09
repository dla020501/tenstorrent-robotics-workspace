"""Persistent six-output FP64 compact Newton iteration for the world solver."""
import numpy as np
from .storage import ROOT,DATA,read_json
from .mujoco_newton_fp64_runtime_v2 import DeviceNewtonFP64Linear
from .mujoco_newton_raw_direction_runtime import DeviceRawNewtonDirection
from .mujoco_newton_fp64_search_runtime_v3 import DeviceNewtonFP64Search

class FP64Iteration:
 def __init__(self,device,utils):
  import torch,ttnn as tt
  self.tt,self.device,self.utils=tt,device,utils;self.trace=None;self.replays=0;self.captures=0
  metadata=read_json(DATA/'decplm/mujoco-adaptive/newton-fp64-iteration-v1/reference.json')['metadata']
  self.linear=DeviceNewtonFP64Linear(device,16,metadata[0]);self.direction=DeviceRawNewtonDirection(device,16);self.search=DeviceNewtonFP64Search(device,16,metadata)
  def zeros(shape,dtype=tt.float32):return tt.from_torch(torch.zeros(shape,dtype=torch.uint32 if dtype==tt.uint32 else torch.float32),dtype=dtype,layout=tt.ROW_MAJOR_LAYOUT,device=device)
  self.output_slots=[zeros(shape,tt.uint32 if i==3 else tt.float32) for i,shape in enumerate(((16,54),(16,228),(16,54),(16,),(16,),(16,)))]
  self.error_slot=zeros((16,),tt.uint32);self.diagnostics=zeros((16,16));self.slots=None
 def prepare(self,inputs):
  self.slots=[self.tt.clone(inputs[i]) for i in (0,1,2,4,5,6,7,3)];self.setup(inputs);self.run()
 def setup(self,inputs,zero=None):
  for i,target in zip((0,1,2,4,5,6,7,3),self.slots,strict=True):self.tt.copy(inputs[i],target)
  self.search.reset()
 def diagnostic(self):
  tt=self.tt;grid=self.device.compute_with_storage_grid_size();points=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(16)];cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in points]);args=tt.RuntimeArgs();tensors=[self.search.raw,self.diagnostics]
  for i,c in enumerate(points):args[c.x][c.y]=[t.buffer_address() for t in tensors]+[i]
  accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
  kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_newton_diagnostics_reader.cpp'),core_ranges=cores,compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
  cb=tt.CBDescriptor(total_size=4096,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
  tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
 def run(self):
  tt=self.tt;self.linear(*self.slots[:7]);self.direction(*self.linear.outputs[:2]);self.search(self.slots[:7],self.slots[7],self.direction.raw);self.diagnostic()
  values=[tt.slice(x,[0,0],[16,n],[1,1]) for x,n in ((self.search.acc,54),(self.search.force,228),(self.search.reaction,54))]
  values+=[tt.reshape(tt.slice(self.search.flags,[0,0],[16,1],[1,1]),(16,))]
  values+=[tt.reshape(tt.slice(self.diagnostics,[0,i],[16,i+1],[1,1]),(16,)) for i in (0,1)]
  for source,target in zip(values,self.output_slots,strict=True):tt.copy(source,target)
  tt.copy(self.output_slots[0],self.slots[0]);tt.copy(tt.reshape(tt.slice(self.search.flags,[0,1],[16,2],[1,1]),(16,)),self.error_slot)
 def capture(self):
  tt=self.tt;tt.synchronize_device(self.device);self.trace=tt.begin_trace_capture(self.device,cq_id=0)
  try:self.run()
  finally:tt.end_trace_capture(self.device,self.trace,cq_id=0)
  self.captures+=1
 def __call__(self):
  if self.trace is None:self.run()
  else:self.tt.execute_trace(self.device,self.trace,cq_id=0,blocking=True);self.replays+=1
  if any(self.utils.get_control_flags(self.error_slot)):raise FloatingPointError('FP64 compact Newton nonfinite or non-SPD direction')
  return self.output_slots
