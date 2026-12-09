"""FP32 RDT residual+gate forward/backward, streaming one tile at a time.

Each 32-row group has one gate vector, stored in row zero. Backward aliases
grad_output for the identity input and computes branch/gate gradients here.
Padded tokens must have zero upstream gradient. No device opening or copies
between host and device occur in these programs.
"""
import ttnn
import ttl


@ttl.operation(grid=(1, 1), fp32_dest_acc_en=True)
def gated_residual_forward(x: ttnn.Tensor, branch: ttnn.Tensor,
                           gate: ttnn.Tensor, output: ttnn.Tensor):
    groups = x.shape[0] // 32
    columns = x.shape[1] // 32
    xb = ttl.make_dataflow_buffer_like(x, shape=(1, 1), block_count=1)
    hb = ttl.make_dataflow_buffer_like(branch, shape=(1, 1), block_count=1)
    gb = ttl.make_dataflow_buffer_like(gate, shape=(1, 1), block_count=1)
    yb = ttl.make_dataflow_buffer_like(output, shape=(1, 1), block_count=1)

    @ttl.compute()
    def compute():
        for _ in range(groups * columns):
            with xb.wait() as xv, hb.wait() as hv, gb.wait() as gv, yb.reserve() as yv:
                gate_full = ttl.block.broadcast(gv, dims=[0], shape=(1, 1))
                yv.store(xv + hv * gate_full)

    @ttl.datamovement()
    def read():
        for row in range(groups):
            for col in range(columns):
                with xb.reserve() as xv, hb.reserve() as hv, gb.reserve() as gv:
                    tx = ttl.copy(x[row:row+1, col:col+1], xv)
                    th = ttl.copy(branch[row:row+1, col:col+1], hv)
                    tg = ttl.copy(gate[row:row+1, col:col+1], gv)
                    tx.wait()
                    th.wait()
                    tg.wait()

    @ttl.datamovement()
    def write():
        for row in range(groups):
            for col in range(columns):
                with yb.wait() as yv:
                    transfer = ttl.copy(yv, output[row:row+1, col:col+1])
                    transfer.wait()


@ttl.operation(grid=(1, 1), fp32_dest_acc_en=True)
def gated_residual_backward(branch: ttnn.Tensor, gate: ttnn.Tensor,
                            grad_output: ttnn.Tensor, grad_branch: ttnn.Tensor,
                            grad_gate: ttnn.Tensor):
    groups = branch.shape[0] // 32
    columns = branch.shape[1] // 32
    hb = ttl.make_dataflow_buffer_like(branch, shape=(1, 1), block_count=1)
    gb = ttl.make_dataflow_buffer_like(gate, shape=(1, 1), block_count=1)
    db = ttl.make_dataflow_buffer_like(grad_output, shape=(1, 1), block_count=1)
    dhb = ttl.make_dataflow_buffer_like(grad_branch, shape=(1, 1), block_count=1)
    dgb = ttl.make_dataflow_buffer_like(grad_gate, shape=(1, 1), block_count=1)

    @ttl.compute()
    def compute():
        for _ in range(groups * columns):
            with hb.wait() as hv, gb.wait() as gv, db.wait() as dy, dhb.reserve() as dh, dgb.reserve() as dg:
                gate_full = ttl.block.broadcast(gv, dims=[0], shape=(1, 1))
                dh.store(dy * gate_full)
                dg.store(ttl.math.reduce_sum(dy * hv, dims=[0]))

    @ttl.datamovement()
    def read():
        for row in range(groups):
            for col in range(columns):
                with hb.reserve() as hv, gb.reserve() as gv, db.reserve() as dy:
                    th = ttl.copy(branch[row:row+1, col:col+1], hv)
                    tg = ttl.copy(gate[row:row+1, col:col+1], gv)
                    td = ttl.copy(grad_output[row:row+1, col:col+1], dy)
                    th.wait()
                    tg.wait()
                    td.wait()

    @ttl.datamovement()
    def write():
        for row in range(groups):
            for col in range(columns):
                with dhb.wait() as dh, dgb.wait() as dg:
                    th = ttl.copy(dh, grad_branch[row:row+1, col:col+1])
                    tg = ttl.copy(dg, grad_gate[row:row+1, col:col+1])
                    th.wait()
                    tg.wait()
