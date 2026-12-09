"""Run a small TT-NN operation and compare it with the CPU result."""
import torch
import ttnn

torch.manual_seed(0)
a = torch.rand((32, 32), dtype=torch.bfloat16)
b = torch.rand((32, 32), dtype=torch.bfloat16)
device = ttnn.open_device(device_id=0)
try:
    ta = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    result = ttnn.to_torch(ttnn.add(ta, tb))
    torch.testing.assert_close(result, a + b, rtol=0.01, atol=0.01)
    print("TT-NN NPU add verified against CPU (32x32 bfloat16).")
finally:
    ttnn.close_device(device)
