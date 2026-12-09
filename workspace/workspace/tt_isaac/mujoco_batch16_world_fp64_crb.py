"""FP64 composite inertia stage in the controlled private-state Newton world."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_fp64_newton import BatchWorld as PreviousWorld
from .mujoco_crb_fp64_runtime_v2 import FP64CRB
class BatchWorld(PreviousWorld):
 def __init__(self,device,utils,initial,parameters):
  super().__init__(device,utils,initial,parameters)
  p=read_json(DATA/'decplm/mujoco-adaptive/crb-fp64-v1/native-v3.json')
  assert p['passed'] and closed(p['sources_sha256'])
  self.dynamics.programs['crb']=FP64CRB(device,utils)
  self.traced_programs=[*self.dynamics.programs.values(),*self.solver.programs]
