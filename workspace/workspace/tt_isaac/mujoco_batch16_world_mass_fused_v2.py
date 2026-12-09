"""Replace generated mass-factor graph with a validated persistent FP32 program."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_factor_dma_v1 import BatchWorld as Previous
from .mujoco_mass_factor_runtime_v3 import Factor
class BatchWorld(Previous):
 def __init__(self,*args):
  super().__init__(*args)
  proof=read_json(DATA/'decplm/mujoco-adaptive/mass-factor-native-v3/native.json');assert proof['passed'] and closed(proof['sources_sha256'])
  edge=read_json(DATA/'decplm/mujoco-adaptive/mass-factor-edges-v2/native.json');assert edge['passed'] and closed(edge['sources_sha256'])
  self.mass_factor=Factor(args[0]);program=self.dynamics.programs['factor_m']
  def main(values):
   assert len(values)==1
   return [self.mass_factor(values[0])]
  program.module._main=main
