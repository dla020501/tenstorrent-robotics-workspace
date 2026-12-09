"""Experimental DD Newton direction with device FP64 exceptional replay."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_split_assembly_v2 import BatchWorld as PreviousWorld
from .mujoco_dd_direction_runtime_v1 import DeviceDDDirection
class BatchWorld(PreviousWorld):
 def __init__(self,device,utils,initial,parameters):
  super().__init__(device,utils,initial,parameters)
  root=DATA/'decplm/mujoco-adaptive'
  for name in ('dd-solve-guarded-native-v2','dd-solve-guarded-adversarial-v2'):
   p=read_json(root/name/'native.json');assert p['passed'] and closed(p['sources_sha256'])
  iteration=self.solver.compact.iteration;iteration.direction=DeviceDDDirection(device,*iteration.linear.outputs[:2])
