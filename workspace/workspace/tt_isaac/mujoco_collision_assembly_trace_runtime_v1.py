"""Static supported-group assembly traces, gated by device group flags."""
class Captured:
 def __init__(self,device,tt,run):
  self.device,self.tt,self.run=device,tt,run
  self.trace=None;self.replays=0
 def capture(self):
  self.tt.synchronize_device(self.device);trace=self.tt.begin_trace_capture(self.device,cq_id=0)
  try:self.run()
  finally:self.tt.end_trace_capture(self.device,trace,cq_id=0)
  self.trace=trace
 def __call__(self):
  if self.trace is None:return self.run()
  self.tt.synchronize_device(self.device)
  self.tt.execute_trace(self.device,self.trace,cq_id=0,blocking=True);self.replays+=1

class Assembly:
 def __init__(self,collision):
  self.c=collision;self.original=collision.assemble
  self.indices=[i for i,g in enumerate(collision.groups) if g['id'] in collision.providers]
  self.groups=Captured(collision.device,collision.tt,self.run_groups)
  self.pack=Captured(collision.device,collision.tt,self.run_pack)
  self.programs=[self.groups,self.pack]
  collision.assemble=self
 def run_groups(self):
  c=self.c;c.launch('mujoco_batch_collision_reset_reader.cpp',[*c.raw,c.status],[],4096)
  for i in self.indices:
   spec=c.groups[i];g=spec['id'];p=c.providers[g]
   c.launch('mujoco_batch_collision_group_reader.cpp',[*p.outputs,c.broadphase.raw_groups,*c.raw,c.status],[i,spec['contact_start'],p.pairs,p.slots,c.capacities[g],c.modes[g]],16384)
 def run_pack(self):
  c=self.c;c.launch('mujoco_batch_collision_pack_reader.cpp',[*c.raw,*c.outputs],[],65536)
 def capture(self):
  self.run_groups();self.run_pack();self.c.control(self.c.status)
  for p in self.programs:p.capture()
 def __call__(self,active):
  if self.groups.trace is None:return self.original(active)
  assert all(i in self.indices for i in active)
  self.groups()
  if any(self.c.control(self.c.status)):raise FloatingPointError('Invalid active narrowphase contact output/diagnostic')
  self.pack();return self.c.outputs
