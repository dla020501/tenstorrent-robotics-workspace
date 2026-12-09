"""Persistent, per-solve input preparation trace; no physics readback."""
class Preparation:
 def __init__(self,search):
  self.search=search;self.original=search.prepare_inputs;self.device=search.device
  self.trace=None;self.replays=0;self.captures=0;self.inputs=None;self.addresses=None
 def __call__(self,values,free):
  addresses=tuple(v.buffer_address() for v in [*values,free])
  if self.trace is None:
   self.original(values,free);self.inputs=(values,free);self.addresses=addresses
  else:
   assert addresses==self.addresses
   self.search.tt.execute_trace(self.device,self.trace,cq_id=0,blocking=True);self.replays+=1
 def capture(self):
  tt=self.search.tt;assert self.inputs is not None and self.trace is None
  self.original(*self.inputs);tt.synchronize_device(self.device)
  self.trace=tt.begin_trace_capture(self.device,cq_id=0)
  try:self.original(*self.inputs)
  finally:tt.end_trace_capture(self.device,self.trace,cq_id=0)
  self.captures+=1
