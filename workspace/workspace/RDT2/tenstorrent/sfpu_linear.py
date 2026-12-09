"""Direct tiled linear algebra with FP32 SFPU accumulation on device.

Each core reuses a bounded weight block for eight output rows. Reader kernels
extract the input row directly from tiled DRAM; no expanded matrix operands
or host math are used. Output pack is the only BF16 arithmetic rounding.
"""
from pathlib import Path

import ttnn


def linear(x, weight, bias=None):
    assert x.dtype == weight.dtype and x.dtype in (ttnn.bfloat16, ttnn.float32)
    assert x.layout == weight.layout == ttnn.TILE_LAYOUT
    assert tuple(x.shape)[:-2] == tuple(weight.shape)[:-2]
    batches = 1
    for size in tuple(x.shape)[:-2]:
        batches *= size
    m, k = tuple(x.shape)[-2:]
    n, wk = tuple(weight.shape)[-2:]
    assert k == wk and m > 0 and n > 0 and k > 0
    device = x.device()
    assert weight.device() == device
    if bias is not None:
        assert batches == 1 and bias.dtype == x.dtype and bias.device() == device
        assert bias.shape[-1] == n and all(s == 1 for s in tuple(bias.shape)[:-1])
    kt, nt, slices = (k+31)//32, (n+31)//32, (m+7)//8
    chunk = min(8, kt)
    tasks = batches * nt * slices
    grid = device.compute_with_storage_grid_size()
    cores = min(tasks, grid.x*grid.y)
    coordinates = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(cores)]
    core_ranges = ttnn.CoreRangeSet([ttnn.CoreRange(coord, coord) for coord in coordinates])
    output = ttnn.empty(tuple(x.shape)[:-2] + (m,n), dtype=x.dtype, layout=ttnn.TILE_LAYOUT,
                         device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    tensors = [x, weight, bias if bias is not None else output, output]
    page_size = 4096 if x.dtype == ttnn.float32 else 2048
    header = [m,n,kt,nt,slices,tasks,cores,chunk,int(bias is not None),page_size]
    accessors = []
    for tensor in tensors:
        accessors.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    runtime = [(coord,[i]) for i,coord in enumerate(coordinates)]
    common = [tensor.buffer_address() for tensor in tensors]
    config = ttnn.ComputeConfigDescriptor()
    config.math_fidelity = ttnn.MathFidelity.HiFi4
    config.fp32_dest_acc_en = True
    config.dst_full_sync_en = True
    config.math_approx_mode = False
    config.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32] * 64
    root = Path(__file__).parent / 'kernels'
    kernels = [ttnn.KernelDescriptor(kernel_source=str((root / f'sfpu_linear_{name}.cpp').resolve()),
                 core_ranges=core_ranges, compile_time_args=header + ([] if name == 'compute' else accessors),
                 runtime_args=runtime, common_runtime_args=common, config=kernel_config)
               for name,kernel_config in [('reader',ttnn.ReaderConfigDescriptor()),
                                          ('compute',config), ('writer',ttnn.WriterConfigDescriptor())]]
    pages = [2,chunk,1,2,8,1]
    cbs = [ttnn.CBDescriptor(total_size=page_count*(4096 if i == 4 else page_size), core_ranges=core_ranges,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i,
                  data_format=ttnn.float32 if i == 4 else x.dtype, page_size=4096 if i == 4 else page_size)])
           for i,page_count in enumerate(pages)]
    assert sum(page_count*(4096 if i == 4 else page_size) for i,page_count in enumerate(pages)) <= 90112
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))
    return output
