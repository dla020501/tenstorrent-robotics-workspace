"""Experimental 12/24-row CNN arithmetic matching original CPU ZEN/PST blocks."""
from pathlib import Path
import ttnn


def conv_large(x,weight,bias,width,stride,padding_left):
    assert x.dtype==weight.dtype==bias.dtype==ttnn.float32
    assert x.layout==weight.layout==bias.layout==ttnn.ROW_MAJOR_LAYOUT
    assert tuple(x.shape)[:2]==tuple(weight.shape)[:2]==(1,1)
    time,channels=tuple(x.shape)[-2:];outputs,stored_inner=tuple(weight.shape)[-2:]
    assert width in [1,3] and outputs%16==0
    assert channels in [2,6,12,256,512,1024]
    assert channels*width in [6,18,36,256,512,768,1536,3072]
    assert stored_inner==(channels*width+31)//32*32 and tuple(bias.shape)==(1,1,1,outputs)
    assert (time,stride) in [(24,1),(12,1),(24,2),(25,2)]
    assert padding_left==(1 if width==3 and stride==1 else 0)
    device=x.device();assert weight.device()==bias.device()==device
    if channels%32:x=ttnn.pad(x,[(0,0),(0,0),(0,0),(0,(-channels)%32)],value=0.0)
    rows=time//stride
    output=ttnn.empty((1,1,rows,outputs),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,memory_config=ttnn.DRAM_MEMORY_CONFIG)
    grid=device.compute_with_storage_grid_size();count=min(outputs//16,grid.x*grid.y)
    coordinates=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(count)]
    cores=ttnn.CoreRangeSet([ttnn.CoreRange(c,c) for c in coordinates])
    tensors=[x,weight,bias,output];arguments=[channels,outputs,time,width,stride,padding_left,rows,count]
    for tensor in tensors:arguments.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    kernel=ttnn.KernelDescriptor(kernel_source=str((Path(__file__).parent/'kernels/rvq/ordered_conv_zen.cpp').resolve()),
        core_ranges=cores,compile_time_args=arguments,runtime_args=[(c,[i]) for i,c in enumerate(coordinates)],
        common_runtime_args=[t.buffer_address() for t in tensors],config=ttnn.ReaderConfigDescriptor())
    scratch=(time*((channels+31)//32*32)+stored_inner+16+rows*16)*4
    cb=ttnn.CBDescriptor(total_size=scratch,core_ranges=cores,format_descriptors=[ttnn.CBFormatDescriptor(
        buffer_index=0,data_format=ttnn.float32,page_size=scratch)])
    ttnn.generic_op(tensors,ttnn.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
    return output
