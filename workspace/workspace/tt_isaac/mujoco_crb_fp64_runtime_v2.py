"""Device software FP64 CRB, with persistent FP32 outputs and traced execution."""
import numpy as np
from .storage import ROOT,DATA
class FP64CRB:
 def __init__(self,device,utils):
  import torch,ttnn as tt
  self.tt,self.device,self.utils=tt,device,utils;self.trace=None;self.replays=0;self.captures=0;self.input_slots=None
  def upload(x,dtype=tt.float32):return tt.from_torch(torch.from_numpy(x.copy()),dtype=dtype,layout=tt.ROW_MAJOR_LAYOUT,device=device)
  with np.load(DATA/'decplm/mujoco-adaptive/crb-fp64-v1/metadata.npz') as z:
   meta=np.zeros((1,256),np.int32)
   for offset,key in ((0,'parent'),(64,'body'),(128,'ancestor')):meta[0,offset:offset+54]=z[key]
   real=np.zeros((1,64),np.float64);real[0,:54]=z['armature']
  self.meta=upload(meta.view('uint32'),tt.uint32);self.real=upload(real.view('uint32'),tt.uint32)
  self.raw=[upload(np.zeros((16*54,w),np.float32)) for w in (16,64)]
  self.output_slots=[upload(np.zeros((16,54,w),np.float32)) for w in (10,54)]
 def run(self,values):
  tt=self.tt;inputs=[]
  for value,width in zip(values,(6,10)):
   value=tt.reshape(tt.to_layout(value,tt.ROW_MAJOR_LAYOUT),(16*54,width));inputs.append(tt.pad(value,[(0,0),(0,16-width)],0.))
  tensors=[*inputs,self.meta,self.real,*self.raw];grid=self.device.compute_with_storage_grid_size();points=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(16)]
  cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in points]);args=tt.RuntimeArgs()
  for e,c in enumerate(points):args[c.x][c.y]=[*[t.buffer_address() for t in tensors],e]
  acc=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
  kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_crb_fp64_reader.cpp'),core_ranges=cores,compile_time_args=acc,runtime_args=args,config=tt.ReaderConfigDescriptor())
  cb=tt.CBDescriptor(total_size=65536,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
  tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
  for raw,out,width in zip(self.raw,self.output_slots,(10,54)):
   tt.copy(tt.reshape(tt.slice(raw,[0,0],[16*54,width],[1,1]),(16,54,width)),out)
  return self.output_slots
 def prepare_trace(self,values,device):
  assert device is self.device
  self.input_slots=[self.tt.clone(self.tt.to_layout(v,self.tt.ROW_MAJOR_LAYOUT)) for v in values];self.run(self.input_slots)
  for source,target in zip(values,self.input_slots):self.tt.copy(self.tt.to_layout(source,target.layout),target)
 def capture(self):
  tt=self.tt;tt.synchronize_device(self.device);self.trace=tt.begin_trace_capture(self.device,cq_id=0)
  try:self.run(self.input_slots)
  finally:tt.end_trace_capture(self.device,self.trace,cq_id=0)
  self.captures+=1
 def __call__(self,values):
  if self.input_slots is None:return self.run(values)
  for source,target in zip(values,self.input_slots):self.tt.copy(self.tt.to_layout(source,target.layout),target)
  if self.trace is None:return self.run(self.input_slots)
  self.tt.synchronize_device(self.device);self.tt.execute_trace(self.device,self.trace,cq_id=0,blocking=True);self.replays+=1
  return self.output_slots
