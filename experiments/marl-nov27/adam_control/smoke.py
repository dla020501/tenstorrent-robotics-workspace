import torch
import torch_xla
torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
device=torch_xla.device()
assert torch_xla.runtime.device_type()=='TT'
y=(torch.tensor([1.25,2.75],device=device)+torch.tensor([4.,5.],device=device)).cpu()
assert y.tolist()==[5.25,7.75]
print(device,y)
