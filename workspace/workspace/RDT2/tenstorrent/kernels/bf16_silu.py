"""SiLU with BF16 boundaries and FP32 intermediates, one streamed tile.

Stock TTML backward rounds sigmoid, 1-sigmoid, the affine derivative, and
its product separately to BF16. Match PyTorch's single output rounding.
"""
import ttnn
import ttl


@ttl.operation(grid=(1, 1), fp32_dest_acc_en=True)
def bf16_silu_forward(x: ttnn.Tensor, output: ttnn.Tensor):
    groups = x.shape[0] // 32
    columns = x.shape[1] // 32
    xb = ttl.make_dataflow_buffer_like(x, shape=(1, 1), block_count=1)
    yb = ttl.make_dataflow_buffer_like(output, shape=(1, 1), block_count=1)

    @ttl.compute()
    def compute():
        for _ in range(groups * columns):
            with xb.wait() as xv, yb.reserve() as yv:
                yv.store(xv * ttl.math.sigmoid(xv))

    @ttl.datamovement()
    def read():
        for row in range(groups):
            for col in range(columns):
                with xb.reserve() as xv:
                    transfer = ttl.copy(x[row:row+1, col:col+1], xv)
                    transfer.wait()

    @ttl.datamovement()
    def write():
        for row in range(groups):
            for col in range(columns):
                with yb.wait() as yv:
                    transfer = ttl.copy(yv, output[row:row+1, col:col+1])
                    transfer.wait()


@ttl.operation(grid=(1, 1), fp32_dest_acc_en=True)
def bf16_silu_backward(x: ttnn.Tensor, grad_output: ttnn.Tensor, grad_x: ttnn.Tensor):
    groups = x.shape[0] // 32
    columns = x.shape[1] // 32
    xb = ttl.make_dataflow_buffer_like(x, shape=(1, 1), block_count=1)
    db = ttl.make_dataflow_buffer_like(grad_output, shape=(1, 1), block_count=1)
    gb = ttl.make_dataflow_buffer_like(grad_x, shape=(1, 1), block_count=1)

    @ttl.compute()
    def compute():
        for _ in range(groups * columns):
            with xb.wait() as xv, db.wait() as dy, gb.reserve() as dx:
                sigmoid = ttl.math.sigmoid(xv)
                one = ttl.block.fill(1.0, shape=(1, 1), dtype=ttnn.float32)
                dx.store(dy * sigmoid * (one + xv * (one - sigmoid)))

    @ttl.datamovement()
    def read():
        for row in range(groups):
            for col in range(columns):
                with xb.reserve() as xv, db.reserve() as dy:
                    tx = ttl.copy(x[row:row+1, col:col+1], xv)
                    td = ttl.copy(grad_output[row:row+1, col:col+1], dy)
                    tx.wait()
                    td.wait()

    @ttl.datamovement()
    def write():
        for row in range(groups):
            for col in range(columns):
                with gb.wait() as dx:
                    transfer = ttl.copy(dx, grad_x[row:row+1, col:col+1])
                    transfer.wait()
