"""Fixed RVQ FP32 normalization/distance with original CPU accumulation order.

All arithmetic runs on worker dataflow RISC-V cores. This deliberately uses
IEEE scalar operations for exact rounding; performance remains unqualified.
It is an experimental primitive, not the default frozen codec path.
"""
from pathlib import Path
import ttnn


def ordered_distance(query,codebook):
    assert query.dtype==codebook.dtype==ttnn.float32
    assert tuple(query.shape)==(1,1,3,32) and tuple(codebook.shape)==(1,1,1024,32)
    device=query.device();assert codebook.device()==device
    query,codebook=[ttnn.to_layout(t,ttnn.ROW_MAJOR_LAYOUT) for t in [query,codebook]]
    distance,product=[ttnn.empty((1,1,3,1024),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,memory_config=ttnn.DRAM_MEMORY_CONFIG) for _ in range(2)]
    normalized_query=ttnn.empty_like(query);normalized_books=ttnn.empty_like(codebook)
    tensors=[query,codebook,distance,normalized_query,normalized_books,product]
    accessors=[]
    for tensor in tensors:accessors.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    grid=device.compute_with_storage_grid_size();assert grid.x*grid.y>=32
    coordinates=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(32)]
    cores=ttnn.CoreRangeSet([ttnn.CoreRange(c,c) for c in coordinates])
    kernel=ttnn.KernelDescriptor(
        kernel_source=str((Path(__file__).parent/'kernels/rvq/ordered_distance.cpp').resolve()),
        core_ranges=cores,compile_time_args=accessors,
        runtime_args=[(c,[i]) for i,c in enumerate(coordinates)],
        common_runtime_args=[t.buffer_address() for t in tensors],config=ttnn.ReaderConfigDescriptor())
    scratch=ttnn.CBDescriptor(total_size=8192,core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0,data_format=ttnn.uint32,page_size=8192)])
    ttnn.generic_op(tensors,ttnn.ProgramDescriptor(kernels=[kernel],cbs=[scratch],semaphores=[]))
    return {'distances':distance,'normalized_query':normalized_query,
        'normalized_books':normalized_books,'products':product}
