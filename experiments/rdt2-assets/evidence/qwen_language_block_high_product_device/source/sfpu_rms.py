"""Two-pass tiled RMS normalization with bounded L1 and FP32 SFPU math.

One core owns each 32-row group. Forward saves FP32 inverse RMS; backward
streams the row dot and input adjoint. BF16 and FP32 preserve their IO dtype.
"""
import struct
from pathlib import Path

import ttnn
import ttml


def rms(x,epsilon=1e-6,gradient=None,inverse=None):
    assert x.dtype in (ttnn.bfloat16,ttnn.float32) and x.layout == ttnn.TILE_LAYOUT
    assert tuple(x.shape)[:2] == (1,1)
    rows,width = tuple(x.shape)[-2:]
    assert rows % 32 == width % 32 == 0 and epsilon > 0
    backward = gradient is not None
    device = x.device()
    if backward:
        assert gradient.dtype == x.dtype and tuple(gradient.shape) == tuple(x.shape)
        assert inverse.dtype == ttnn.float32 and tuple(inverse.shape) == (1,1,rows,32)
    else:
        inverse = ttnn.empty((1,1,rows,32),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,
                             device=device,memory_config=ttnn.DRAM_MEMORY_CONFIG)
    output = ttnn.empty_like(x)
    groups = rows//32
    grid = device.compute_with_storage_grid_size()
    cores = min(groups,grid.x*grid.y)
    coordinates = [ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(cores)]
    ranges = ttnn.CoreRangeSet([ttnn.CoreRange(c,c) for c in coordinates])
    tensors = [x,gradient if backward else x,inverse,output]
    assert all(t.device() == device for t in tensors)
    header = [groups,width//32,cores,int(backward),
              struct.unpack('<I',struct.pack('<f',1/width))[0],
              struct.unpack('<I',struct.pack('<f',epsilon))[0]]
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
    kernels = [ttnn.KernelDescriptor(kernel_source=str((root/f'sfpu_rms_{name}.cpp').resolve()),
        core_ranges=ranges,compile_time_args=header+([] if name=='compute' else accessors),
        runtime_args=[(c,[i]) for i,c in enumerate(coordinates)],
        common_runtime_args=[t.buffer_address() for t in tensors],config=cfg)
        for name,cfg in [('reader',ttnn.ReaderConfigDescriptor()),('compute',config),('writer',ttnn.WriterConfigDescriptor())]]
    tile_bytes=4096 if x.dtype==ttnn.float32 else 2048
    cbs = [ttnn.CBDescriptor(total_size=pages*size,core_ranges=ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i,data_format=dtype,page_size=size)])
        for i,(pages,size,dtype) in enumerate([(2,tile_bytes,x.dtype),(2,tile_bytes,x.dtype),
            (1,4096,ttnn.float32),(2,tile_bytes,x.dtype),(1,4096,ttnn.float32),(1,4096,ttnn.float32)])]
    ttnn.generic_op(tensors,ttnn.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[]))
    return output,inverse


class StreamingRMS(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,epsilon):
        value = x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        output,inverse = rms(value,epsilon)
        ctx.epsilon = epsilon
        ctx.save_for_backward(value,inverse)
        return output

    @staticmethod
    def backward(ctx,dy):
        x,inverse = ctx.saved_tensors
        return rms(x,ctx.epsilon,dy,inverse)[0]
