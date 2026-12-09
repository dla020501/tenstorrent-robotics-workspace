"""Tensor FP32 assembly feeding the existing raw FP64 direction and search."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .decplm_world import Program

class TensorLinear:
 def __init__(self,device,utils):
  root=DATA/'decplm/mujoco-adaptive/batch16-solver-opt-v1'
  proof=read_json(root/'audit.json');assert proof['passed'] and closed(proof['sources_sha256'])
  self.program=Program(root/'linear/codegen/graph_0',utils);self.device=device;self.outputs=None
 def __call__(self,*values):
  if not self.program.fixed_slots_ready:self.program.prepare_trace(values,self.device)
  else:self.program(values)
  self.outputs=self.program.output_slots
  return self.outputs
