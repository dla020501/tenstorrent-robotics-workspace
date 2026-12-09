"""FP32 pairwise dot products using SFPU multiplication and row reduction.

The output has one result per logical row in column zero. Matrix preparation
and output compaction stay on device in the caller.
"""
import ttnn
import ttl


@ttl.operation(grid=(1, 1), fp32_dest_acc_en=True)
def fp32_row_dot(a: ttnn.Tensor, b: ttnn.Tensor, output: ttnn.Tensor):
    groups = a.shape[0] // 32
    columns = a.shape[1] // 32
    ab = ttl.make_dataflow_buffer_like(a, shape=(1, columns), block_count=1)
    bb = ttl.make_dataflow_buffer_like(b, shape=(1, columns), block_count=1)
    ob = ttl.make_dataflow_buffer_like(output, shape=(1, 1), block_count=1)

    @ttl.compute()
    def compute():
        for _ in range(groups):
            with ab.wait() as av, bb.wait() as bv, ob.reserve() as ov:
                ov.store(ttl.math.reduce_sum(av * bv, dims=[1]))

    @ttl.datamovement()
    def read():
        for row in range(groups):
            with ab.reserve() as av, bb.reserve() as bv:
                ta = ttl.copy(a[row:row+1, 0:columns], av)
                tb = ttl.copy(b[row:row+1, 0:columns], bv)
                ta.wait()
                tb.wait()

    @ttl.datamovement()
    def write():
        for row in range(groups):
            with ob.wait() as ov:
                transfer = ttl.copy(ov, output[row:row+1, 0:1])
                transfer.wait()


@ttl.operation(grid=(1, 1), fp32_dest_acc_en=True)
def fp32_row_dot_stream(a: ttnn.Tensor, b: ttnn.Tensor, output: ttnn.Tensor):
    """Bound L1 usage for the 9216-wide condition-projection adjoint."""
    groups = a.shape[0] // 32
    columns = a.shape[1] // 32
    chunk = 8
    assert columns % chunk == 0
    ab = ttl.make_dataflow_buffer_like(a, shape=(1, chunk), block_count=1)
    bb = ttl.make_dataflow_buffer_like(b, shape=(1, chunk), block_count=1)
    accumulator = ttl.make_dataflow_buffer_like(output, shape=(1, 1), block_count=2)
    partial = ttl.make_dataflow_buffer_like(output, shape=(1, 1), block_count=1)
    ob = ttl.make_dataflow_buffer_like(output, shape=(1, 1), block_count=1)

    @ttl.compute()
    def compute():
        for _ in range(groups):
            with accumulator.reserve() as initial:
                initial.store(ttl.block.fill(0.0, shape=(1, 1), dtype=ttnn.float32))
            for _ in range(columns // chunk):
                with ab.wait() as av, bb.wait() as bv, partial.reserve() as reduced:
                    reduced.store(ttl.math.reduce_sum(av * bv, dims=[1]))
                with partial.wait() as reduced, accumulator.wait() as previous:
                    with accumulator.reserve() as following:
                        following.store(previous + reduced)
            with accumulator.wait() as total, ob.reserve() as ov:
                ov.store(total)

    @ttl.datamovement()
    def read():
        for row in range(groups):
            for col in range(columns // chunk):
                with ab.reserve() as av, bb.reserve() as bv:
                    ta = ttl.copy(a[row:row+1, col*chunk:(col+1)*chunk], av)
                    tb = ttl.copy(b[row:row+1, col*chunk:(col+1)*chunk], bv)
                    ta.wait()
                    tb.wait()

    @ttl.datamovement()
    def write():
        for row in range(groups):
            with ob.wait() as ov:
                transfer = ttl.copy(ov, output[row:row+1, 0:1])
                transfer.wait()
