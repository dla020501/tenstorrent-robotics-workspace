"""Native exact BF16 decomposition into two four-significant-bit operands."""
from pathlib import Path
import ttnn


def split(value):
    assert value.dtype==ttnn.bfloat16 and value.layout==ttnn.TILE_LAYOUT
    assert tuple(value.shape)[:2]==(1,1)
    rows,width=tuple(value.shape)[-2:]
    assert rows%32==width%32==0
    high,low=ttnn.empty_like(value),ttnn.empty_like(value)
    tiles=rows*width//1024;grid=value.device().compute_with_storage_grid_size();count=min(tiles,grid.x*grid.y)
    coordinates=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(count)]
    full_rows,tail=divmod(count,grid.x);ranges=[]
    if full_rows:ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0,0),ttnn.CoreCoord(grid.x-1,full_rows-1)))
    if tail:ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0,full_rows),ttnn.CoreCoord(tail-1,full_rows)))
    cores=ttnn.CoreRangeSet(ranges);tensors=[value,high,low];arguments=[tiles,count]
    for tensor in tensors:arguments.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    kernel=ttnn.KernelDescriptor(kernel_source=str((Path(__file__).parent/'kernels/mantissa_split/worker.cpp').resolve()),
        core_ranges=cores,compile_time_args=arguments,runtime_args=[(c,[i]) for i,c in enumerate(coordinates)],
        common_runtime_args=[t.buffer_address() for t in tensors],config=ttnn.ReaderConfigDescriptor())
    scratch=ttnn.CBDescriptor(total_size=6144,core_ranges=cores,format_descriptors=[ttnn.CBFormatDescriptor(
        buffer_index=0,data_format=ttnn.bfloat16,page_size=6144)])
    ttnn.generic_op(tensors,ttnn.ProgramDescriptor(kernels=[kernel],cbs=[scratch],semaphores=[]))
    return high,low
