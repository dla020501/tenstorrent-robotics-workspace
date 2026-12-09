"""Device-only compensated divide/sqrt pipeline, a precision prototype."""
from .mujoco_dd_probe_runtime_v3 import Probe as Primitive
class Probe:
 def __init__(self,device,inputs):
  import ttnn as tt
  self.tt,self.inputs=tt,inputs
  self.seed,self.product,self.residual,self.correction,self.finish=[Primitive(device,inputs) for _ in range(5)]
  self.outputs=[tt.empty_like(inputs[0]),tt.empty_like(inputs[0])]
 def __call__(self,operation):
  tt=self.tt;a,b=self.inputs[:2],self.inputs[2:]
  if operation<=2:result=self.seed(operation)
  else:
   seed=self.seed(operation)
   self.product.inputs=[*(b if operation==3 else seed),*seed];product=self.product(2)
   self.residual.inputs=[*a,tt.neg(product[0]),tt.neg(product[1])];residual=self.residual(1)
   denominator=b if operation==3 else [tt.multiply(seed[0],2.,dtype=tt.float32),seed[1]]
   self.correction.inputs=[*residual,*denominator];correction=self.correction(3)
   self.finish.inputs=[*seed,*correction];result=self.finish(1)
   if operation==4:
    mask=tt.eq(a[0],0.);result=[tt.where(mask,0.,x) for x in result]
  for a,b in zip(result,self.outputs):tt.copy(a,b)
  return self.outputs
