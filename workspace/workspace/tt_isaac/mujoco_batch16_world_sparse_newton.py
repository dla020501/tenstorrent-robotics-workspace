"""Skip exact-zero Jacobian products in the validated FP64 Newton Hessian."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_fp64_crb import BatchWorld as PreviousWorld
from .mujoco_newton_fp64_sparse_runtime import DeviceNewtonFP64Linear
class BatchWorld(PreviousWorld):
 def __init__(self,device,utils,initial,parameters):
  super().__init__(device,utils,initial,parameters)
  root=DATA/'decplm/mujoco-adaptive/newton-fp64-v1';proof=read_json(root/'native-sparse-v1.json')
  assert proof['passed'] and proof['bit_exact_previous_device'] and closed(proof['sources_sha256'])
  impratio=read_json(root/'reference.json')['impratio']
  self.solver.compact.iteration.linear=DeviceNewtonFP64Linear(device,16,impratio)
