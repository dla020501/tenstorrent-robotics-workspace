"""Raw Newton direction with DD fast path and device FP64 exceptional replay."""
from .mujoco_dd_factor_column_dma_runtime_v1 import Factor
from .mujoco_dd_triangular_integer_runtime_v11 import Solve
from .mujoco_dd_raw_output_runtime_v3 import Pack
from .mujoco_dd_guarded_direction_runtime_v2 import DeviceGuardedRawDirection
class DeviceDDDirection:
 def __init__(self,device,matrix,gradient):
  self.factor=Factor(device,[matrix,gradient]);self.solve=Solve(device,self.factor.outputs,[gradient,gradient]);self.pack=Pack(device,[*self.solve.outputs,self.factor.status]);self.guard=DeviceGuardedRawDirection(device,16,self.pack.raw);self.raw=self.pack.raw
 def __call__(self,matrix,gradient):
  self.factor.inputs=[matrix,gradient];self.solve.rhs=[gradient,gradient]
  self.factor();self.solve();self.pack();self.guard(matrix,gradient,self.factor.status)
  return self.raw
