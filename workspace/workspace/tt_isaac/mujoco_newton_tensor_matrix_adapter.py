"""Tensor Hessian with the original software FP64 gradient arithmetic."""
from .mujoco_newton_tensor_linear_adapter import TensorLinear
from .mujoco_newton_fp64_gradient_runtime import DeviceNewtonFP64Gradient
from .storage import DATA,read_json
class TensorMatrixPreciseGradient(TensorLinear):
 def __init__(self,device,utils):
  super().__init__(device,utils)
  metadata=read_json(DATA/'decplm/mujoco-adaptive/newton-fp64-v1/reference.json')
  self.gradient=DeviceNewtonFP64Gradient(device,16,metadata['impratio'])
 def __call__(self,*values):
  tensors=super().__call__(*values)
  self.gradient(*values)
  self.outputs=[tensors[0],self.gradient.outputs[1]]
  return self.outputs
