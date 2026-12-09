"""Fused FP32 RMSNorm + AdaLN, and its analytical backward, in TT-Lang.

Rows are padded to 32; each 32-row group has its own scale and shift.
Parameter inputs use only row zero of each 32-row group. Backward returns
per-group weight partials and scale/shift gradients in row zero. The shared
RMSNorm weight gradient must additionally be reduced across groups/batches.
These operations do not transfer tensors, allocate outputs or open devices.
"""
import ttnn
import ttl


@ttl.operation(grid=(1, 1), fp32_dest_acc_en=True)
def rms_adaln_forward(x: ttnn.Tensor, weight: ttnn.Tensor,
                      scale: ttnn.Tensor, shift: ttnn.Tensor, output: ttnn.Tensor):
    width = x.shape[1]
    columns = width // 32
    inverse_width = 1.0 / width
    groups = x.shape[0] // 32
    xb = ttl.make_dataflow_buffer_like(x, shape=(1, columns), block_count=1)
    wb = ttl.make_dataflow_buffer_like(weight, shape=(1, columns), block_count=1)
    sb = ttl.make_dataflow_buffer_like(scale, shape=(1, columns), block_count=1)
    bb = ttl.make_dataflow_buffer_like(shift, shape=(1, columns), block_count=1)
    yb = ttl.make_dataflow_buffer_like(output, shape=(1, columns), block_count=1)

    @ttl.compute()
    def compute():
        for _ in range(groups):
            with xb.wait() as xv, wb.wait() as wv, sb.wait() as sv, bb.wait() as bv, yb.reserve() as yv:
                squares = xv * xv
                mean = ttl.math.reduce_sum(squares, dims=[1]) * ttl.block.fill(inverse_width, shape=(1, 1), dtype=ttnn.float32)
                inverse = ttl.math.rsqrt(mean + ttl.block.fill(0.00001, shape=(1, 1), dtype=ttnn.float32))
                inverse = ttl.block.broadcast(inverse, dims=[1], shape=(1, columns))
                gamma = ttl.block.broadcast(wv, dims=[0], shape=(1, columns))
                modulation = ttl.block.broadcast(sv, dims=[0], shape=(1, columns))
                bias = ttl.block.broadcast(bv, dims=[0], shape=(1, columns))
                yv.store(xv * inverse * gamma * (ttl.block.fill(1.0, shape=(1, columns), dtype=ttnn.float32) + modulation) + bias)

    @ttl.datamovement()
    def read():
        for row in range(groups):
            with xb.reserve() as xv, wb.reserve() as wv, sb.reserve() as sv, bb.reserve() as bv:
                tx = ttl.copy(x[row:row+1, 0:columns], xv)
                tw = ttl.copy(weight[row:row+1, 0:columns], wv)
                ts = ttl.copy(scale[row:row+1, 0:columns], sv)
                tb = ttl.copy(shift[row:row+1, 0:columns], bv)
                tx.wait()
                tw.wait()
                ts.wait()
                tb.wait()

    @ttl.datamovement()
    def write():
        for row in range(groups):
            with yb.wait() as yv:
                transfer = ttl.copy(yv, output[row:row+1, 0:columns])
                transfer.wait()


@ttl.operation(grid=(1, 1), fp32_dest_acc_en=True)
def rms_adaln_grad_input(x: ttnn.Tensor, weight: ttnn.Tensor,
                         scale: ttnn.Tensor, grad_output: ttnn.Tensor,
                         grad_x: ttnn.Tensor):
    width = x.shape[1]
    columns = width // 32
    inverse_width = 1.0 / width
    groups = x.shape[0] // 32
    xb = ttl.make_dataflow_buffer_like(x, shape=(1, columns), block_count=1)
    wb = ttl.make_dataflow_buffer_like(weight, shape=(1, columns), block_count=1)
    sb = ttl.make_dataflow_buffer_like(scale, shape=(1, columns), block_count=1)
    db = ttl.make_dataflow_buffer_like(grad_output, shape=(1, columns), block_count=1)
    dxb = ttl.make_dataflow_buffer_like(grad_x, shape=(1, columns), block_count=1)

    @ttl.compute()
    def compute():
        for _ in range(groups):
            with xb.wait() as xv, wb.wait() as wv, sb.wait() as sv, db.wait() as dy, dxb.reserve() as dx:
                mean = ttl.math.reduce_sum(xv * xv, dims=[1]) * ttl.block.fill(inverse_width, shape=(1, 1), dtype=ttnn.float32)
                inverse = ttl.math.rsqrt(mean + ttl.block.fill(0.00001, shape=(1, 1), dtype=ttnn.float32))
                gamma = ttl.block.broadcast(wv, dims=[0], shape=(1, columns))
                modulation = ttl.block.broadcast(sv, dims=[0], shape=(1, columns))
                q = dy * gamma * (ttl.block.fill(1.0, shape=(1, columns), dtype=ttnn.float32) + modulation)
                dot = ttl.math.reduce_sum(q * xv, dims=[1]) * ttl.block.fill(inverse_width, shape=(1, 1), dtype=ttnn.float32)
                correction = inverse * inverse * dot
                inv_full = ttl.block.broadcast(inverse, dims=[1], shape=(1, columns))
                corr_full = ttl.block.broadcast(correction, dims=[1], shape=(1, columns))
                dx.store(inv_full * (q - xv * corr_full))

    @ttl.datamovement()
    def read():
        for row in range(groups):
            with xb.reserve() as xv, wb.reserve() as wv, sb.reserve() as sv, db.reserve() as dy:
                tx = ttl.copy(x[row:row+1, 0:columns], xv)
                tw = ttl.copy(weight[row:row+1, 0:columns], wv)
                ts = ttl.copy(scale[row:row+1, 0:columns], sv)
                td = ttl.copy(grad_output[row:row+1, 0:columns], dy)
                tx.wait()
                tw.wait()
                ts.wait()
                td.wait()

    @ttl.datamovement()
    def write():
        for row in range(groups):
            with dxb.wait() as dx:
                transfer = ttl.copy(dx, grad_x[row:row+1, 0:columns])
                transfer.wait()


@ttl.operation(grid=(1, 1), fp32_dest_acc_en=True)
def rms_adaln_grad_parameters(x: ttnn.Tensor, weight: ttnn.Tensor,
                              scale: ttnn.Tensor, grad_output: ttnn.Tensor,
                              grad_weight: ttnn.Tensor, grad_scale: ttnn.Tensor,
                              grad_shift: ttnn.Tensor):
    width = x.shape[1]
    columns = width // 32
    inverse_width = 1.0 / width
    groups = x.shape[0] // 32
    full_xb = ttl.make_dataflow_buffer_like(x, shape=(1, columns), block_count=1)
    xb = ttl.make_dataflow_buffer_like(x, shape=(1, 1), block_count=1)
    wb = ttl.make_dataflow_buffer_like(weight, shape=(1, 1), block_count=1)
    sb = ttl.make_dataflow_buffer_like(scale, shape=(1, 1), block_count=1)
    db = ttl.make_dataflow_buffer_like(grad_output, shape=(1, 1), block_count=1)
    # Dedicated CB for row reduction avoids mixed FPU/SFPU unpack requirements.
    drb = ttl.make_dataflow_buffer_like(grad_output, shape=(1, 1), block_count=1)
    dwb = ttl.make_dataflow_buffer_like(grad_weight, shape=(1, 1), block_count=1)
    dsb = ttl.make_dataflow_buffer_like(grad_scale, shape=(1, 1), block_count=1)
    dbb = ttl.make_dataflow_buffer_like(grad_shift, shape=(1, 1), block_count=1)

    @ttl.compute()
    def compute():
        for _ in range(groups):
            with full_xb.wait() as full_x:
                mean = ttl.math.reduce_sum(full_x * full_x, dims=[1]) * ttl.block.fill(inverse_width, shape=(1, 1), dtype=ttnn.float32)
                inverse = ttl.math.rsqrt(mean + ttl.block.fill(0.00001, shape=(1, 1), dtype=ttnn.float32))
                inv_full = ttl.block.broadcast(inverse, dims=[1], shape=(1, 1))
                for _ in range(columns):
                    with xb.wait() as xv, wb.wait() as wv, sb.wait() as sv, db.wait() as dy, drb.wait() as dy_reduce, dwb.reserve() as dw, dsb.reserve() as ds, dbb.reserve() as dbias:
                        normalized = xv * inv_full
                        gamma = ttl.block.broadcast(wv, dims=[0], shape=(1, 1))
                        modulation = ttl.block.broadcast(sv, dims=[0], shape=(1, 1))
                        dw.store(ttl.math.reduce_sum(dy * normalized * (ttl.block.fill(1.0, shape=(1, 1), dtype=ttnn.float32) + modulation), dims=[0]))
                        ds.store(ttl.math.reduce_sum(dy * normalized * gamma, dims=[0]))
                        dbias.store(ttl.math.reduce_sum(dy_reduce, dims=[0]))

    @ttl.datamovement()
    def read():
        for row in range(groups):
            with full_xb.reserve() as full_x:
                tf = ttl.copy(x[row:row+1, 0:columns], full_x)
                tf.wait()
            for col in range(columns):
                with xb.reserve() as xv, wb.reserve() as wv, sb.reserve() as sv, db.reserve() as dy, drb.reserve() as dy_reduce:
                    tx = ttl.copy(x[row:row+1, col:col+1], xv)
                    tw = ttl.copy(weight[row:row+1, col:col+1], wv)
                    ts = ttl.copy(scale[row:row+1, col:col+1], sv)
                    td = ttl.copy(grad_output[row:row+1, col:col+1], dy)
                    tr = ttl.copy(grad_output[row:row+1, col:col+1], dy_reduce)
                    tx.wait()
                    tw.wait()
                    ts.wait()
                    td.wait()
                    tr.wait()

    @ttl.datamovement()
    def write():
        for row in range(groups):
            for col in range(columns):
                with dwb.wait() as dw, dsb.wait() as ds, dbb.wait() as dbias:
                    tw = ttl.copy(dw, grad_weight[row:row+1, col:col+1])
                    ts = ttl.copy(ds, grad_scale[row:row+1, col:col+1])
                    tb = ttl.copy(dbias, grad_shift[row:row+1, col:col+1])
                    tw.wait()
                    ts.wait()
                    tb.wait()
