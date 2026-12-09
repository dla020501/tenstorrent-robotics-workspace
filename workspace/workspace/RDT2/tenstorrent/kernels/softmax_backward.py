"""FP32 softmax VJP for fixed, tile-aligned attention matrices."""
import ttnn
import ttl


@ttl.operation(grid=(1, 1), fp32_dest_acc_en=True)
def fp32_flash_softmax(logits: ttnn.Tensor, maximum: ttnn.Tensor, exponential: ttnn.Tensor):
    """Exponentials before Flash's pre-normalization BF16 cast."""
    groups = logits.shape[0] // 32
    columns = logits.shape[1] // 32
    xb = ttl.make_dataflow_buffer_like(logits, shape=(1, columns), block_count=1)
    mb = ttl.make_dataflow_buffer_like(maximum, shape=(1, 1), block_count=1)
    eb = ttl.make_dataflow_buffer_like(exponential, shape=(1, columns), block_count=1)

    @ttl.compute()
    def compute():
        for _ in range(groups):
            with xb.wait() as xv, mb.wait() as mv, eb.reserve() as ev:
                ev.store(ttl.math.exp(xv - ttl.block.broadcast(mv, dims=[1], shape=(1, columns))))

    @ttl.datamovement()
    def read():
        for row in range(groups):
            with xb.reserve() as xv, mb.reserve() as mv:
                tx = ttl.copy(logits[row:row+1, 0:columns], xv)
                tm = ttl.copy(maximum[row:row+1, 0:1], mv)
                tx.wait()
                tm.wait()

    @ttl.datamovement()
    def write():
        for row in range(groups):
            with eb.wait() as ev:
                te = ttl.copy(ev, exponential[row:row+1, 0:columns])
                te.wait()


@ttl.operation(grid=(1, 1), fp32_dest_acc_en=True)
def fp32_flash_inverse(exponential: ttnn.Tensor, inverse: ttnn.Tensor):
    groups = exponential.shape[0] // 32
    columns = exponential.shape[1] // 32
    inverse_width = 1.0 / exponential.shape[1]
    eb = ttl.make_dataflow_buffer_like(exponential, shape=(1, columns), block_count=1)
    ib = ttl.make_dataflow_buffer_like(inverse, shape=(1, columns), block_count=1)

    @ttl.compute()
    def compute():
        for _ in range(groups):
            with eb.wait() as ev, ib.reserve() as iv:
                mean = ttl.math.reduce_sum(ev, dims=[1]) * ttl.block.fill(inverse_width, shape=(1, 1), dtype=ttnn.float32)
                root = ttl.math.rsqrt(mean)
                reciprocal = root * root * ttl.block.fill(inverse_width, shape=(1, 1), dtype=ttnn.float32)
                iv.store(ttl.block.broadcast(reciprocal, dims=[1], shape=(1, columns)))

    @ttl.datamovement()
    def read():
        for row in range(groups):
            with eb.reserve() as ev:
                te = ttl.copy(exponential[row:row+1, 0:columns], ev)
                te.wait()

    @ttl.datamovement()
    def write():
        for row in range(groups):
            with ib.wait() as iv:
                ti = ttl.copy(iv, inverse[row:row+1, 0:columns])
                ti.wait()


@ttl.operation(grid=(1, 1), fp32_dest_acc_en=True)
def fp32_softmax_forward(logits: ttnn.Tensor, maximum: ttnn.Tensor, output: ttnn.Tensor):
    groups = logits.shape[0] // 32
    columns = logits.shape[1] // 32
    inverse_width = 1.0 / logits.shape[1]
    xb = ttl.make_dataflow_buffer_like(logits, shape=(1, columns), block_count=1)
    mb = ttl.make_dataflow_buffer_like(maximum, shape=(1, 1), block_count=1)
    yb = ttl.make_dataflow_buffer_like(output, shape=(1, columns), block_count=1)

    @ttl.compute()
    def compute():
        for _ in range(groups):
            with xb.wait() as xv, mb.wait() as mv, yb.reserve() as yv:
                maximum_full = ttl.block.broadcast(mv, dims=[1], shape=(1, columns))
                exponential = ttl.math.exp(xv - maximum_full)
                mean = ttl.math.reduce_sum(exponential, dims=[1]) * ttl.block.fill(inverse_width, shape=(1, 1), dtype=ttnn.float32)
                root = ttl.math.rsqrt(mean)
                inverse = root * root * ttl.block.fill(inverse_width, shape=(1, 1), dtype=ttnn.float32)
                inverse_full = ttl.block.broadcast(inverse, dims=[1], shape=(1, columns))
                yv.store(exponential * inverse_full)

    @ttl.datamovement()
    def read():
        for row in range(groups):
            with xb.reserve() as xv, mb.reserve() as mv:
                transfer = ttl.copy(logits[row:row+1, 0:columns], xv)
                maximum_transfer = ttl.copy(maximum[row:row+1, 0:1], mv)
                transfer.wait()
                maximum_transfer.wait()

    @ttl.datamovement()
    def write():
        for row in range(groups):
            with yb.wait() as yv:
                transfer = ttl.copy(yv, output[row:row+1, 0:columns])
                transfer.wait()


@ttl.operation(grid=(1, 1), fp32_dest_acc_en=True)
def fp32_softmax_backward(probability: ttnn.Tensor, grad_output: ttnn.Tensor, grad_input: ttnn.Tensor):
    groups = probability.shape[0] // 32
    columns = probability.shape[1] // 32
    pb = ttl.make_dataflow_buffer_like(probability, shape=(1, columns), block_count=1)
    db = ttl.make_dataflow_buffer_like(grad_output, shape=(1, columns), block_count=1)
    gb = ttl.make_dataflow_buffer_like(grad_input, shape=(1, columns), block_count=1)

    @ttl.compute()
    def compute():
        for _ in range(groups):
            with pb.wait() as p, db.wait() as dy, gb.reserve() as dx:
                dot = ttl.math.reduce_sum(p * dy, dims=[1])
                dot_full = ttl.block.broadcast(dot, dims=[1], shape=(1, columns))
                dx.store(p * (dy - dot_full))

    @ttl.datamovement()
    def read():
        for row in range(groups):
            with pb.reserve() as p, db.reserve() as dy:
                tp = ttl.copy(probability[row:row+1, 0:columns], p)
                td = ttl.copy(grad_output[row:row+1, 0:columns], dy)
                tp.wait()
                td.wait()

    @ttl.datamovement()
    def write():
        for row in range(groups):
            with gb.wait() as dx:
                transfer = ttl.copy(dx, grad_input[row:row+1, 0:columns])
                transfer.wait()
