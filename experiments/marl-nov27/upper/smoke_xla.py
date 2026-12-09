import torch,torch_xla
import torch_xla.debug.metrics as met
from importlib.metadata import version
d=torch_xla.device()
print(d,torch_xla.runtime.device_type(),torch.__version__,version('pjrt-plugin-tt'))
torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
x=torch.ones(1,32,device=d)
p=x.clone().requires_grad_()
m=x*.1
v=x*.02
loss=p.square().mean()
loss.backward()
g=p.grad
m=m*.9+g*.1
v=v*.999+g.square()*.001
p=p-.0005*m/(v.sqrt()+.00001)
torch_xla.sync(wait=True)
print('grad/m/v/p',g.cpu()[0,0],m.cpu()[0,0],v.cpu()[0,0],p.cpu()[0,0])
print('counters',met.counter_names())
