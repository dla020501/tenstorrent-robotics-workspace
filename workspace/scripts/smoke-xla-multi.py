"""Compile an elementwise JAX operation sharded across the 32-chip Galaxy."""
import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

devices = jax.devices("tt")
assert len(devices) == 32, f"Expected 32 TT devices, got {len(devices)}"
mesh = Mesh(np.array(devices).reshape(4, 8), ("rows", "cols"))
sharding = NamedSharding(mesh, P("rows", "cols"))
f = jax.jit(lambda x, y: x + y, in_shardings=(sharding, sharding), out_shardings=sharding)
a = np.arange(1024, dtype=np.float32).reshape(32, 32) / 1024
b = np.ones_like(a)
result = f(a, b)
np.testing.assert_allclose(np.asarray(result.block_until_ready()), a + b, rtol=0.01, atol=0.01)
print(f"TT-XLA JAX NPU add verified across {len(result.addressable_shards)} shards.")
