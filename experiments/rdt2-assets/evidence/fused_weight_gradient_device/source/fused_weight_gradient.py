"""Experimental single-program FP32 weight VJP with BF16 component products.

Splitting, matrix products and accumulation stay on NPU. Local native gates
pass; production uses this for nonsquare decoder projections, with separate
full-model gradient and update/restart qualifications.
"""
from pathlib import Path
import ttnn


def weight_gradient(x,dy):
    assert x.dtype==dy.dtype==ttnn.float32 and x.layout==dy.layout==ttnn.TILE_LAYOUT
    assert tuple(x.shape)[:2]==tuple(dy.shape)[:2]==(1,1)
    m,k=tuple(x.shape)[-2:];assert dy.shape[-2]==m
    n=dy.shape[-1];assert m>0 and k%32==n%32==0
    device=x.device();assert dy.device()==device
    output=ttnn.empty((1,1,n,k),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,
        device=device,memory_config=ttnn.DRAM_MEMORY_CONFIG)
    block=2 if n%64==k%64==0 else 1
    tasks=(n//(32*block))*(k//(32*block));grid=device.compute_with_storage_grid_size();count=min(tasks,grid.x*grid.y)
    coordinates=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(count)]
    full_rows,tail=divmod(count,grid.x);ranges=[]
    if full_rows:ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0,0),ttnn.CoreCoord(grid.x-1,full_rows-1)))
    if tail:ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0,full_rows),ttnn.CoreCoord(tail-1,full_rows)))
    cores=ttnn.CoreRangeSet(ranges)
    tensors=[dy,x,output];accessors=[]
    for tensor in tensors:accessors.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    header=[(m+31)//32,n//32,k//32,tasks,count,m,block]
    compute=ttnn.ComputeConfigDescriptor();compute.fp32_dest_acc_en=True;compute.dst_full_sync_en=True
    compute.math_fidelity=ttnn.MathFidelity.HiFi4;compute.math_approx_mode=False
    compute.unpack_to_dest_mode=[ttnn.UnpackToDestMode.Default]*64
    for index in [0,1,8,10,11]:compute.unpack_to_dest_mode[index]=ttnn.UnpackToDestMode.UnpackToDestFp32
    source=Path(__file__).parent/'kernels/matrix_weight_gradient'
    kernels=[ttnn.KernelDescriptor(kernel_source=str((source/(name+'.cpp')).resolve()),core_ranges=cores,
        compile_time_args=header+([] if name=='compute' else accessors),runtime_args=[(c,[i]) for i,c in enumerate(coordinates)],
        common_runtime_args=[t.buffer_address() for t in tensors],config=config)
        for name,config in [('reader',ttnn.ReaderConfigDescriptor()),('compute',compute),('writer',ttnn.WriterConfigDescriptor())]]
    formats=[(2*block,ttnn.float32,4096)]*2+[(block,ttnn.bfloat16,2048)]*6+[
        (block*block,ttnn.float32,4096),(2*block*block,ttnn.float32,4096),
        (1,ttnn.float32,4096),(1,ttnn.float32,4096)]
    cbs=[ttnn.CBDescriptor(total_size=pages*size,core_ranges=cores,format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=index,data_format=dtype,page_size=size)])
        for index,(pages,dtype,size) in enumerate(formats)]
    ttnn.generic_op(tensors,ttnn.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[]))
    return output
