"""Native original-order SiLU for the fixed frozen RVQ encoder shapes."""
from pathlib import Path
import ttnn


def silu(x):
    assert x.dtype==ttnn.float32 and x.layout==ttnn.ROW_MAJOR_LAYOUT and tuple(x.shape)[:2]==(1,1)
    rows,width=tuple(x.shape)[-2:];assert width%32==0 and width<=2048 and rows*width<=12288
    device=x.device();output=ttnn.empty(tuple(x.shape),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
    tensors=[x,output];arguments=[rows,width]
    for tensor in tensors:arguments.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    core=ttnn.CoreCoord(0,0);cores=ttnn.CoreRangeSet([ttnn.CoreRange(core,core)])
    kernel=ttnn.KernelDescriptor(kernel_source=str((Path(__file__).parent/'kernels/rvq/ordered_silu.cpp').resolve()),
        core_ranges=cores,compile_time_args=arguments,common_runtime_args=[t.buffer_address() for t in tensors],
        config=ttnn.ReaderConfigDescriptor())
    cb=ttnn.CBDescriptor(total_size=rows*width*8,core_ranges=cores,format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=0,data_format=ttnn.float32,page_size=rows*width*8)])
    ttnn.generic_op(tensors,ttnn.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
    return output
