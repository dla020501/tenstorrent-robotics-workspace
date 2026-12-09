from resident_ppo import Engine,cpu,save
from decplm_mujoco.backend import pairwise_mm
from precision_contract import fp32
import torch
e=Engine('xla')
d=torch.tensor([[1.,2.]],dtype=torch.float32).to(e.device)
v=fp32(pairwise_mm(d,d.T),'smoke')
e.sync()
value=cpu(v).item()
assert value==5.
save('smoke.json',dict(value=value,device=str(v.device),dtype=str(v.dtype),counters=e.counters()))
