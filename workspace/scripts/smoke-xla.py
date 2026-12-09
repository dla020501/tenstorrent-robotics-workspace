"""Compile a small JAX function with TT-XLA and compare its NPU result."""
import jax
import jax.numpy as jnp
import numpy as np

devices = jax.devices("tt")
print("TT devices:", devices)
f = jax.jit(lambda x, y: x + y, backend="tt")
a = np.arange(32, dtype=np.float32).reshape(1, 32)
b = np.ones_like(a)
result = np.asarray(f(jnp.asarray(a), jnp.asarray(b)).block_until_ready())
np.testing.assert_allclose(result, a + b, rtol=0.01, atol=0.01)
print("TT-XLA JAX NPU add verified against CPU (1x32 float32).")
