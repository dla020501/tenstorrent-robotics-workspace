"""One native program per fixed 32-token BF16 residual/gate forward or VJP.

The intermediate product is packed to BF16 before the residual add or gate
gradient sum, preserving the original two-operation rounding boundaries.
"""
from pathlib import Path

import ttnn
import ttml


def gated_residual(x,branch,gate,programs,backward=False):
    assert x.dtype == branch.dtype == gate.dtype == ttnn.bfloat16
    assert tuple(x.shape) == tuple(branch.shape) and tuple(x.shape)[:3] == (1,1,32)
    width = x.shape[-1]
    assert width % 32 == 0 and tuple(gate.shape) == (1,1,1,width)
    device = x.device()
    output = ttnn.empty_like(x)
    grad_gate = ttnn.empty_like(gate) if backward else gate
    tensors = [x,branch,gate,output,grad_gate]
    assert all(t.layout == ttnn.TILE_LAYOUT and t.device() == device for t in tensors)
    key = width,backward
    if key in programs:
        owner,kernels,program = programs[key]
        assert owner == device
        for kernel in kernels:
            kernel.common_runtime_args = [t.buffer_address() for t in tensors]
        # ProgramDescriptor owns value copies of the kernel descriptors.
        program.kernels = kernels
        ttnn.generic_op(tensors,program)
        return output,grad_gate
    grid = device.compute_with_storage_grid_size()
    cores = min(width//32,grid.x*grid.y)
    coordinates = [ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(cores)]
    ranges = ttnn.CoreRangeSet([ttnn.CoreRange(c,c) for c in coordinates])
    header = [width//32,cores,int(backward)]
    accessors = []
    for tensor in tensors:
        accessors.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    config = ttnn.ComputeConfigDescriptor()
    config.fp32_dest_acc_en = True
    config.dst_full_sync_en = True
    config.math_approx_mode = False
    config.math_fidelity = ttnn.MathFidelity.HiFi4
    config.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32]*64
    root = Path(__file__).parent/'kernels'
    kernels = [ttnn.KernelDescriptor(kernel_source=str((root/f'sfpu_gated_residual_{name}.cpp').resolve()),
        core_ranges=ranges,compile_time_args=header+([] if name=='compute' else accessors),
        runtime_args=[(c,[i]) for i,c in enumerate(coordinates)],
        common_runtime_args=[t.buffer_address() for t in tensors],config=cfg)
        for name,cfg in [('reader',ttnn.ReaderConfigDescriptor()),('compute',config),('writer',ttnn.WriterConfigDescriptor())]]
    cbs = [ttnn.CBDescriptor(total_size=2048,core_ranges=ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i,data_format=ttnn.bfloat16,page_size=2048)])
        for i in range(6)]
    program = ttnn.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[])
    programs[key] = device,kernels,program
    ttnn.generic_op(tensors,program)
    return output,grad_gate


class FusedGatedResidual(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,branch,gate,programs):
        values = [t.get_value(ttml.autograd.PreferredPrecision.NATIVE) for t in [x,branch,gate]]
        ctx.save_for_backward(*values[1:])
        ctx.programs = programs
        return gated_residual(*values,programs)[0]

    @staticmethod
    def backward(ctx,dy):
        branch,gate = ctx.saved_tensors
        grad_branch,grad_gate = gated_residual(dy,branch,gate,ctx.programs,True)
        return dy,grad_branch,grad_gate
