"""Materialize a TT Transformers weight and verify an operation on TT hardware."""
import torch
import ttnn
from tt_transformers.modules.lazy_weight import LazyWeight

torch.manual_seed(42)
source = torch.rand((32, 32), dtype=torch.bfloat16)
mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1))
try:
    weight = LazyWeight(source=source, device=mesh, dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    tensor = weight.get_device_weight()
    actual = ttnn.to_torch(ttnn.add(tensor, tensor))
    torch.testing.assert_close(actual, source + source, rtol=0.01, atol=0.01)
    print("TT Transformers LazyWeight and TT-NN NPU operation verified against CPU.")
finally:
    ttnn.close_mesh_device(mesh)
