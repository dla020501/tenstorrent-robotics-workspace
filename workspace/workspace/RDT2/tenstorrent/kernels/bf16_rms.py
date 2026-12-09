"""BF16 RMS normalization with FP32 intermediate math in both directions.

The gain remains a separate BF16 multiplication. The pinned compiler cannot
lower mixed BF16/F32 tiles, so this source expresses FP32 math; native lowering
changes only boundary CB formats/page sizes to BF16. FP32 unpack and BF16 pack
perform the conversions without standalone cast launches. The CPU simulator
models those boundary casts explicitly. Tile-aligned rows/width; eps=1e-5.
"""
import ttnn
import ttl


@ttl.operation(grid=(1, 1), fp32_dest_acc_en=True)
def bf16_rms_forward(x: ttnn.Tensor, output: ttnn.Tensor, *, epsilon=0.00001):
    groups = x.shape[0] // 32
    columns = x.shape[1] // 32
    inverse_width = 1.0 / x.shape[1]
    xb = ttl.make_dataflow_buffer_like(x, shape=(1, columns), block_count=1)
    yb = ttl.make_dataflow_buffer_like(output, shape=(1, columns), block_count=1)

    @ttl.compute()
    def compute():
        for _ in range(groups):
            with xb.wait() as xv, yb.reserve() as yv:
                values = xv
                mean = ttl.math.reduce_sum(values * values, dims=[1]) * ttl.block.fill(inverse_width, shape=(1, 1), dtype=ttnn.float32)
                inverse = ttl.math.rsqrt(mean + ttl.block.fill(epsilon, shape=(1, 1), dtype=ttnn.float32))
                inverse_full = ttl.block.broadcast(inverse, dims=[1], shape=(1, columns))
                yv.store(values * inverse_full)

    @ttl.datamovement()
    def read():
        for row in range(groups):
            with xb.reserve() as xv:
                transfer = ttl.copy(x[row:row+1, 0:columns], xv)
                transfer.wait()

    @ttl.datamovement()
    def write():
        for row in range(groups):
            with yb.wait() as yv:
                transfer = ttl.copy(yv, output[row:row+1, 0:columns])
                transfer.wait()


@ttl.operation(grid=(1, 1), fp32_dest_acc_en=True)
def bf16_rms_backward(x: ttnn.Tensor, grad_output: ttnn.Tensor, grad_x: ttnn.Tensor, *, epsilon=0.00001):
    groups = x.shape[0] // 32
    columns = x.shape[1] // 32
    inverse_width = 1.0 / x.shape[1]
    xb = ttl.make_dataflow_buffer_like(x, shape=(1, columns), block_count=1)
    db = ttl.make_dataflow_buffer_like(grad_output, shape=(1, columns), block_count=1)
    gb = ttl.make_dataflow_buffer_like(grad_x, shape=(1, columns), block_count=1)

    @ttl.compute()
    def compute():
        for _ in range(groups):
            with xb.wait() as xv, db.wait() as dy, gb.reserve() as dx:
                values = xv
                gradient = dy
                mean = ttl.math.reduce_sum(values * values, dims=[1]) * ttl.block.fill(inverse_width, shape=(1, 1), dtype=ttnn.float32)
                inverse = ttl.math.rsqrt(mean + ttl.block.fill(epsilon, shape=(1, 1), dtype=ttnn.float32))
                dot = ttl.math.reduce_sum(gradient * values, dims=[1]) * ttl.block.fill(inverse_width, shape=(1, 1), dtype=ttnn.float32)
                correction = inverse * inverse * dot
                inverse_full = ttl.block.broadcast(inverse, dims=[1], shape=(1, columns))
                correction_full = ttl.block.broadcast(correction, dims=[1], shape=(1, columns))
                dx.store(inverse_full * (gradient - values * correction_full))

    @ttl.datamovement()
    def read():
        for row in range(groups):
            with xb.reserve() as xv, db.reserve() as dy:
                tx = ttl.copy(x[row:row+1, 0:columns], xv)
                td = ttl.copy(grad_output[row:row+1, 0:columns], dy)
                tx.wait()
                td.wait()

    @ttl.datamovement()
    def write():
        for row in range(groups):
            with gb.wait() as dx:
                transfer = ttl.copy(dx, grad_x[row:row+1, 0:columns])
                transfer.wait()
