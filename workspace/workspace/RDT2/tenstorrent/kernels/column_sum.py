"""One BF16 output rounding after a full-FP32 sum across headed token rows."""
import ttnn
import ttl


@ttl.operation(grid=(1, 1), fp32_dest_acc_en=True)
def bf16_column_sum(x: ttnn.Tensor, output: ttnn.Tensor):
    rows = x.shape[0] // 32
    columns = x.shape[1] // 32
    xb = ttl.make_dataflow_buffer_like(x, shape=(1, 1), block_count=1)
    partial = ttl.make_dataflow_buffer_like(output, shape=(1, 1), block_count=1)
    accumulator = ttl.make_dataflow_buffer_like(output, shape=(1, 1), block_count=2)
    ob = ttl.make_dataflow_buffer_like(output, shape=(1, 1), block_count=1)

    @ttl.compute()
    def compute():
        for _ in range(columns):
            with accumulator.reserve() as initial:
                initial.store(ttl.block.fill(0.0, shape=(1, 1), dtype=ttnn.float32))
            for _ in range(rows):
                with xb.wait() as value, partial.reserve() as reduced:
                    reduced.store(ttl.math.reduce_sum(value, dims=[0]))
                with partial.wait() as reduced, accumulator.wait() as previous:
                    with accumulator.reserve() as following:
                        following.store(previous + reduced)
            with accumulator.wait() as total, ob.reserve() as out:
                out.store(total)

    @ttl.datamovement()
    def read():
        for col in range(columns):
            for row in range(rows):
                with xb.reserve() as value:
                    transfer = ttl.copy(x[row:row+1, col:col+1], value)
                    transfer.wait()

    @ttl.datamovement()
    def write():
        for col in range(columns):
            with ob.wait() as out:
                transfer = ttl.copy(out, output[0:1, col:col+1])
                transfer.wait()
