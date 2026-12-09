"""Experimental original-order GroupNorm for the fixed RVQ encoder shapes."""
from pathlib import Path
import ttnn


def group_norm(x,weight,bias):
    assert x.dtype==weight.dtype==bias.dtype==ttnn.float32
    assert x.layout==weight.layout==bias.layout==ttnn.ROW_MAJOR_LAYOUT
    assert tuple(x.shape)[:2]==(1,1)
    time,channels=tuple(x.shape)[-2:];size=time*channels
    assert channels%32==0 and channels<=2048 and size%128==0 and size<=12288
    assert tuple(weight.shape)==tuple(bias.shape)==(1,1,1,channels)
    device=x.device();assert weight.device()==bias.device()==device
    output=ttnn.empty(tuple(x.shape),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
    stats=ttnn.empty((1,1,1,8),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
    tensors=[x,weight,bias,output,stats];arguments=[channels,time]
    for tensor in tensors:arguments.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    core=ttnn.CoreCoord(0,0);cores=ttnn.CoreRangeSet([ttnn.CoreRange(core,core)])
    kernel=ttnn.KernelDescriptor(kernel_source=str((Path(__file__).parent/'kernels/rvq/ordered_norm.cpp').resolve()),
        core_ranges=cores,compile_time_args=arguments,common_runtime_args=[t.buffer_address() for t in tensors],
        config=ttnn.ReaderConfigDescriptor())
    scratch=(2*size+2*channels+8)*4
    cb=ttnn.CBDescriptor(total_size=scratch,core_ranges=cores,format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=0,data_format=ttnn.float32,page_size=scratch)])
    ttnn.generic_op(tensors,ttnn.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
    return output,stats
