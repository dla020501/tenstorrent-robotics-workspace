"""Experimental six-row native convolution with observed original MKL ordering."""
from pathlib import Path
import ttnn


def conv6(x,weight,bias,stride,padding_left):
    assert x.dtype==weight.dtype==bias.dtype==ttnn.float32
    assert x.layout==weight.layout==bias.layout==ttnn.ROW_MAJOR_LAYOUT
    assert tuple(x.shape)[:2]==tuple(weight.shape)[:2]==(1,1)
    time,channels=tuple(x.shape)[-2:];outputs,inner=tuple(weight.shape)[-2:]
    assert channels%32==0 and channels<=2048 and outputs%16==0
    width=inner//channels
    assert width in [1,3] and inner==channels*width and inner%8==0
    assert tuple(bias.shape)==(1,1,1,outputs)
    assert (time,width,stride,padding_left) in [(6,3,1,1),(6,1,1,0),(12,3,2,0),(13,3,2,0)]
    device=x.device();assert weight.device()==bias.device()==device
    output=ttnn.empty((1,1,6,outputs),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,memory_config=ttnn.DRAM_MEMORY_CONFIG)
    grid=device.compute_with_storage_grid_size();count=min(outputs//16,grid.x*grid.y)
    coordinates=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(count)]
    cores=ttnn.CoreRangeSet([ttnn.CoreRange(c,c) for c in coordinates])
    tensors=[x,weight,bias,output];arguments=[channels,outputs,time,width,stride,padding_left,count]
    for tensor in tensors:arguments.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    kernel=ttnn.KernelDescriptor(kernel_source=str((Path(__file__).parent/'kernels/rvq/ordered_conv_pst.cpp').resolve()),
        core_ranges=cores,compile_time_args=arguments,runtime_args=[(c,[i]) for i,c in enumerate(coordinates)],
        common_runtime_args=[t.buffer_address() for t in tensors],config=ttnn.ReaderConfigDescriptor())
    scratch=(time*channels+inner+16+6*16)*4
    cb=ttnn.CBDescriptor(total_size=scratch,core_ranges=cores,format_descriptors=[ttnn.CBFormatDescriptor(
        buffer_index=0,data_format=ttnn.float32,page_size=scratch)])
    ttnn.generic_op(tensors,ttnn.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
    return output
