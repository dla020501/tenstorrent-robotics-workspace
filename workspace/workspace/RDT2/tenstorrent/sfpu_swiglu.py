"""Streamed BF16 SiLU/gate product, with both input adjoints in one program.

Keep the existing SiLU pack and multiplication rounding boundaries. This
primitive is shared by the FM, Qwen vision and Qwen language FFNs.
"""
from pathlib import Path

import ttnn
import ttml


def swiglu(gate,up,programs,dy=None):
    shape = tuple(gate.shape)
    assert len(shape) == 4 and shape[:2] == (1,1)
    assert shape == tuple(up.shape) and gate.dtype == up.dtype == ttnn.bfloat16
    backward = dy is not None
    seed = dy if backward else gate
    assert tuple(seed.shape) == shape and seed.dtype == ttnn.bfloat16
    device = gate.device()
    out_gate = ttnn.empty_like(gate)
    out_up = ttnn.empty_like(up) if backward else out_gate
    tensors = [gate,up,seed,out_gate,out_up]
    assert all(t.layout == ttnn.TILE_LAYOUT and t.device() == device for t in tensors)
    key = shape,backward
    if key in programs:
        owner,kernels,program = programs[key]
        assert owner == device
        for kernel in kernels:
            kernel.common_runtime_args = [t.buffer_address() for t in tensors]
        program.kernels = kernels
        ttnn.generic_op(tensors,program)
        return out_gate,out_up
    tiles = ((shape[-2]+31)//32)*((shape[-1]+31)//32)
    grid = device.compute_with_storage_grid_size()
    cores = min(tiles,grid.x*grid.y)
    coordinates = [ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(cores)]
    ranges = ttnn.CoreRangeSet([ttnn.CoreRange(c,c) for c in coordinates])
    header = [tiles,cores,int(backward)]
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
    kernels = [ttnn.KernelDescriptor(kernel_source=str((root/f'sfpu_swiglu_{name}.cpp').resolve()),
        core_ranges=ranges,compile_time_args=header+([] if name=='compute' else accessors),
        runtime_args=[(c,[i]) for i,c in enumerate(coordinates)],
        common_runtime_args=[t.buffer_address() for t in tensors],config=cfg)
        for name,cfg in [('reader',ttnn.ReaderConfigDescriptor()),('compute',config),('writer',ttnn.WriterConfigDescriptor())]]
    cbs = [ttnn.CBDescriptor(total_size=2048,core_ranges=ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i,data_format=ttnn.bfloat16,page_size=2048)])
        for i in range(7)]
    program = ttnn.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[])
    programs[key] = device,kernels,program
    ttnn.generic_op(tensors,program)
    return out_gate,out_up


class FusedSwiGLU(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,gate,up,programs):
        values = [t.get_value(ttml.autograd.PreferredPrecision.NATIVE) for t in [gate,up]]
        ctx.save_for_backward(*values)
        ctx.programs = programs
        return swiglu(*values,programs)[0]

    @staticmethod
    def backward(ctx,dy):
        gate,up = ctx.saved_tensors
        return swiglu(gate,up,ctx.programs,dy)
