"""Experimental DD Newton direction with device FP64 exceptional replay."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_assembly_trace_v2 import BatchWorld as PreviousWorld
from .mujoco_dd_broadcast_direction_runtime_v1 import DeviceDDDirection
class BatchWorld(PreviousWorld):
 def __init__(self,device,utils,initial,parameters):
  super().__init__(device,utils,initial,parameters)
  root=DATA/'decplm/mujoco-adaptive'
  for name in ('dd-solve-broadcast-native-v1','dd-solve-broadcast-adversarial-v1'):
   p=read_json(root/name/'native.json');assert p['passed'] and closed(p['sources_sha256'])
  iteration=self.solver.compact.iteration;iteration.direction=DeviceDDDirection(device,*iteration.linear.outputs[:2])
