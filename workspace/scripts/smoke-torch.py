"""Verify PyTorch's TT compilation backend on a Tenstorrent device."""
import torch
import tt_torch
import torch_xla.core.xla_model as xm

device = xm.xla_device()
f = torch.compile(lambda x, y: x + y, backend="tt")
a = torch.ones((1, 32), dtype=torch.bfloat16)
b = torch.full_like(a, 2)
result = f(a.to(device), b.to(device)).cpu()
torch.testing.assert_close(result, a + b, rtol=0.01, atol=0.01)
print("Forge/XLA PyTorch NPU add verified against CPU (1x32 bfloat16).")
