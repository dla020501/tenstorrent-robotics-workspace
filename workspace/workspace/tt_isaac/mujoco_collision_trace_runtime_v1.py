"""Narrowphase trace replay on shared persistent geometry slots."""
class TracedProvider:
 def __init__(self,raw,inputs):
  self.raw,self.inputs=raw,inputs
  self.trace=None;self.replays=0
 def __getattr__(self,name):return getattr(self.raw,name)
 def capture(self):
  tt=self.tt;tt.synchronize_device(self.device)
  trace=tt.begin_trace_capture(self.device,cq_id=0)
  try:self.raw(*self.inputs)
  finally:tt.end_trace_capture(self.device,trace,cq_id=0)
  self.trace=trace
 def __call__(self,*inputs):
  if self.trace is None:return self.raw(*inputs)
  assert all(a.buffer_address()==b.buffer_address() for a,b in zip(inputs,self.inputs,strict=True))
  self.tt.synchronize_device(self.device)
  self.tt.execute_trace(self.device,self.trace,cq_id=0,blocking=True);self.replays+=1

class TracedCollision:
 def __init__(self,collision):
  import torch
  from .mujoco_collision_raw_runtime_v1 import RawProvider
  self.collision=collision;tt=collision.tt
  self.inputs=[tt.from_torch(torch.zeros(shape,dtype=torch.float32),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=collision.device) for shape in ((collision.b,118,3),(collision.b,118,3,3))]
  self.programs=[TracedProvider(p if isinstance(p,RawProvider) else RawProvider(p),self.inputs) for p in collision.providers.values()]
  collision.providers=dict(zip(collision.providers,self.programs,strict=True))
 def __getattr__(self,name):return getattr(self.collision,name)
 def copy_inputs(self,inputs):
  for source,target in zip(inputs,self.inputs,strict=True):self.tt.copy(self.tt.to_layout(source,self.tt.ROW_MAJOR_LAYOUT),target)
 def capture(self):
  # Prime all kernel signatures before capturing any trace.
  for p in self.programs:p.raw(*self.inputs)
  for p in self.programs:p.capture()
 def __call__(self,*inputs):
  self.copy_inputs(inputs)
  return self.collision(*self.inputs)
