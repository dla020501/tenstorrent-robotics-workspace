"""Preparation-trace world with exact DMA triangular vector copies."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_triangular_dma_v1 import BatchWorld as Previous
from .mujoco_dd_feedback_direction_runtime_v1 import DeviceDDDirection
class BatchWorld(Previous):
 def __init__(self,*args):
  super().__init__(*args)
  for name in ('dd-triangular-feedback-native-v2','dd-triangular-feedback-adversarial-v1'):
   proof=read_json(DATA/'decplm/mujoco-adaptive'/name/'native.json');assert proof['passed'] and closed(proof['sources_sha256'])
  iteration=self.solver.compact.iteration
  iteration.direction=DeviceDDDirection(iteration.device,*iteration.linear.outputs[:2])
