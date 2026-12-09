"""Run one Blacksmith model training step on TT and compare with the CPU."""
import copy
import torch
import torch_xla.core.xla_model as xm
import torch_xla.runtime as xr
import tt_torch
from blacksmith.models.torch.mnist.mnist_linear import MNISTLinear

if xr.device_type() != "TT":
    raise RuntimeError(f"Expected TT backend, got {xr.device_type()}")
torch.manual_seed(42)
cpu = MNISTLinear(32, 32, 32, bias=False).to(dtype=torch.bfloat16)
model = copy.deepcopy(cpu).to(xm.xla_device())
model.compile(backend="tt")
x = torch.rand((32, 32), dtype=torch.bfloat16)
target = torch.zeros_like(x)
cpu_optim = torch.optim.SGD(cpu.parameters(), lr=0.01)
optim = torch.optim.SGD(model.parameters(), lr=0.01)
cpu_loss = (cpu(x) - target).square().mean()
cpu_loss.backward()
cpu_optim.step()
loss = (model(x.to(xm.xla_device())) - target.to(xm.xla_device())).square().mean()
loss.backward()
optim.step()
xm.mark_step()
torch.testing.assert_close(loss.detach().cpu(), cpu_loss.detach(), rtol=0.05, atol=0.01)
for actual, expected in zip(model.parameters(), cpu.parameters()):
    torch.testing.assert_close(actual.detach().cpu(), expected.detach(), rtol=0.05, atol=0.01)
print("Blacksmith MNISTLinear TT training step verified against CPU.")
