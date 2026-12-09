"""Experimental single-program bilateral FP32 product, including device splits.

Original-layout operands can be transposed by the reader/compute program without
materializing a full transposed tensor. Production remains on its qualified path.
"""
from pathlib import Path
import ttnn


def matmul(first,second,transpose_first=False,transpose_second=False):
    assert first.dtype in (ttnn.float32,ttnn.bfloat16) and second.dtype in (ttnn.float32,ttnn.bfloat16)
    assert first.layout==second.layout==ttnn.TILE_LAYOUT and first.device()==second.device()
    assert tuple(first.shape)[:2]==tuple(second.shape)[:2]==(1,1)
    m,k=tuple(first.shape)[-2:][::-1] if transpose_first else tuple(first.shape)[-2:]
    kb,n=tuple(second.shape)[-2:][::-1] if transpose_second else tuple(second.shape)[-2:]
    assert k==kb and all(value>0 and value%32==0 for value in [m,k,n])
    bm,bn=(2,2) if m%64==n%64==0 else (1,4) if n%128==0 else (1,1)
    mt,nt,kt=m//32,n//32,k//32;tasks=(mt//bm)*(nt//bn)
    device=first.device();grid=device.compute_with_storage_grid_size();count=min(tasks,grid.x*grid.y)
    coordinates=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(count)]
    rows,tail=divmod(count,grid.x);ranges=[]
    if rows:ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0,0),ttnn.CoreCoord(grid.x-1,rows-1)))
    if tail:ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0,rows),ttnn.CoreCoord(tail-1,rows)))
    cores=ttnn.CoreRangeSet(ranges)
    output=ttnn.empty((1,1,m,n),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
    tensors=[first,second,output];accessors=[]
    for tensor in tensors:accessors.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    sizes=[4096 if tensor.dtype==ttnn.float32 else 2048 for tensor in tensors[:2]]
    header=[mt,nt,kt,tasks,count,bm,bn,int(transpose_first),int(transpose_second),*sizes]
    compute=ttnn.ComputeConfigDescriptor();compute.fp32_dest_acc_en=True;compute.dst_full_sync_en=True
    compute.math_fidelity=ttnn.MathFidelity.HiFi4;compute.math_approx_mode=False
    compute.unpack_to_dest_mode=[ttnn.UnpackToDestMode.Default]*64
    for index in [0,1,8,9,10,11,20]:compute.unpack_to_dest_mode[index]=ttnn.UnpackToDestMode.UnpackToDestFp32
    source=Path(__file__).parent/'kernels/bilateral_matmul'
    kernels=[ttnn.KernelDescriptor(kernel_source=str((source/(name+'.cpp')).resolve()),core_ranges=cores,
        compile_time_args=header+([] if name=='compute' else accessors),runtime_args=[(c,[i]) for i,c in enumerate(coordinates)],
        common_runtime_args=[t.buffer_address() for t in tensors],config=config)
        for name,config in [('reader',ttnn.ReaderConfigDescriptor()),('compute',compute),('writer',ttnn.WriterConfigDescriptor())]]
    formats=[(2*bm,first.dtype,sizes[0]),(2*bn,second.dtype,sizes[1])]
    formats += [(bm,ttnn.bfloat16,2048)]*3+[(bn,ttnn.bfloat16,2048)]*3
    formats += [(14*bm*bn,ttnn.float32,4096),(2*bm*bn,ttnn.float32,4096)]+[(1,ttnn.float32,4096)]*2
    formats += [(bm,ttnn.bfloat16,2048)]*3+[(bn,ttnn.bfloat16,2048)]*3
    formats += [(1,ttnn.bfloat4_b,576),(1,ttnn.bfloat16,2048),(bm*bn,ttnn.float32,4096)]
    cbs=[ttnn.CBDescriptor(total_size=pages*size,core_ranges=cores,format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=index,data_format=dtype,page_size=size)])
        for index,(pages,dtype,size) in enumerate(formats)]
    ttnn.generic_op(tensors,ttnn.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[]))
    return output
