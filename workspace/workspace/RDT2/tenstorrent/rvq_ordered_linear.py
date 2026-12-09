"""Original CPU-order three-row quantizer projections; not yet codec default."""
from pathlib import Path
import ttnn


def project(x,weight,bias):
    assert x.dtype==weight.dtype==bias.dtype==ttnn.float32
    assert x.layout==weight.layout==bias.layout==ttnn.ROW_MAJOR_LAYOUT
    assert tuple(x.shape)[:3]==(1,1,3) and tuple(weight.shape)[:2]==(1,1)
    k=x.shape[-1];n=weight.shape[-2]
    assert (k,n) in [(256,32),(32,256)] and weight.shape[-1]==k and tuple(bias.shape)==(1,1,1,n)
    device=x.device();assert weight.device()==bias.device()==device
    output=ttnn.empty((1,1,3,n),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
    grid=device.compute_with_storage_grid_size();count=min(n//16,grid.x*grid.y)
    coords=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(count)]
    cores=ttnn.CoreRangeSet([ttnn.CoreRange(c,c) for c in coords])
    tensors=[x,weight,bias,output];arguments=[k,n,count]
    for tensor in tensors:arguments.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    kernel=ttnn.KernelDescriptor(kernel_source=str((Path(__file__).parent/'kernels/rvq/ordered_linear.cpp').resolve()),
        core_ranges=cores,compile_time_args=arguments,runtime_args=[(c,[i]) for i,c in enumerate(coords)],
        common_runtime_args=[t.buffer_address() for t in tensors],config=ttnn.ReaderConfigDescriptor())
    scratch=(4*k+16+48)*4
    cb=ttnn.CBDescriptor(total_size=scratch,core_ranges=cores,format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=0,data_format=ttnn.float32,page_size=scratch)])
    ttnn.generic_op(tensors,ttnn.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
    return output
