"""Preparation-trace world with exact DMA triangular vector copies."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_preparation_trace_v1 import BatchWorld as Previous
from .mujoco_dd_dma_direction_runtime_v1 import DeviceDDDirection
class BatchWorld(Previous):
 def __init__(self,*args):
  super().__init__(*args)
  for name in ('dd-triangular-dma-native-v1','dd-triangular-dma-adversarial-v1'):
   proof=read_json(DATA/'decplm/mujoco-adaptive'/name/'native.json');assert proof['passed'] and closed(proof['sources_sha256'])
  iteration=self.solver.compact.iteration
  iteration.direction=DeviceDDDirection(iteration.device,*iteration.linear.outputs[:2])
