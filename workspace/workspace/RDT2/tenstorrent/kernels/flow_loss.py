"""Fixed RDT2 24x20 FP32 MSE, with zero padding to one 32x32 tile.

The forward result occupies element (0, 0). The backward scalar seed is in
the same position; its other elements are ignored. No host tensor math.
"""
import ttnn
import ttl


@ttl.operation(grid=(1, 1), fp32_dest_acc_en=True)
def flow_mse_forward(prediction: ttnn.Tensor, target: ttnn.Tensor, output: ttnn.Tensor):
    inverse_count = 1.0 / 480.0
    pb = ttl.make_dataflow_buffer_like(prediction, shape=(1, 1), block_count=1)
    tb = ttl.make_dataflow_buffer_like(target, shape=(1, 1), block_count=1)
    ob = ttl.make_dataflow_buffer_like(output, shape=(1, 1), block_count=1)

    @ttl.compute()
    def compute():
        with pb.wait() as p, tb.wait() as t, ob.reserve() as y:
            delta = p - t
            rows = ttl.math.reduce_sum(delta * delta, dims=[1])
            total = ttl.math.reduce_sum(rows, dims=[0])
            y.store(total * ttl.block.fill(inverse_count, shape=(1, 1), dtype=ttnn.float32))

    @ttl.datamovement()
    def read():
        with pb.reserve() as p, tb.reserve() as t:
            pp = ttl.copy(prediction[0:1, 0:1], p)
            tt = ttl.copy(target[0:1, 0:1], t)
            pp.wait()
            tt.wait()

    @ttl.datamovement()
    def write():
        with ob.wait() as y:
            transfer = ttl.copy(y, output[0:1, 0:1])
            transfer.wait()


@ttl.operation(grid=(1, 1), fp32_dest_acc_en=True)
def flow_mse_backward(prediction: ttnn.Tensor, target: ttnn.Tensor,
                      grad_output: ttnn.Tensor, grad_prediction: ttnn.Tensor):
    derivative_scale = 2.0 / 480.0
    pb = ttl.make_dataflow_buffer_like(prediction, shape=(1, 1), block_count=1)
    tb = ttl.make_dataflow_buffer_like(target, shape=(1, 1), block_count=1)
    db = ttl.make_dataflow_buffer_like(grad_output, shape=(1, 1), block_count=1)
    gb = ttl.make_dataflow_buffer_like(grad_prediction, shape=(1, 1), block_count=1)

    @ttl.compute()
    def compute():
        with pb.wait() as p, tb.wait() as t, db.wait() as dy, gb.reserve() as dx:
            seed = ttl.block.broadcast(dy, dims=[0, 1], shape=(1, 1))
            dx.store((p - t) * seed * ttl.block.fill(derivative_scale, shape=(1, 1), dtype=ttnn.float32))

    @ttl.datamovement()
    def read():
        with pb.reserve() as p, tb.reserve() as t, db.reserve() as dy:
            pp = ttl.copy(prediction[0:1, 0:1], p)
            tt = ttl.copy(target[0:1, 0:1], t)
            dd = ttl.copy(grad_output[0:1, 0:1], dy)
            pp.wait()
            tt.wait()
            dd.wait()

    @ttl.datamovement()
    def write():
        with gb.wait() as dx:
            transfer = ttl.copy(dx, grad_prediction[0:1, 0:1])
            transfer.wait()
