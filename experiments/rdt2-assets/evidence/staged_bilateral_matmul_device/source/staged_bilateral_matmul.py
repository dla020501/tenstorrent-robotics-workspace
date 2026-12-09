"""Two-phase single-program product: prepare operands once, reuse their parts."""
from pathlib import Path
import torch
import ttnn


def matmul(first,second,transpose_first=False,transpose_second=False):
    assert first.dtype in (ttnn.float32,ttnn.bfloat16) and second.dtype in (ttnn.float32,ttnn.bfloat16)
    assert first.layout==second.layout==ttnn.TILE_LAYOUT and first.device()==second.device()
    assert tuple(first.shape)[:2]==tuple(second.shape)[:2]==(1,1)
    m,k=tuple(first.shape)[-2:][::-1] if transpose_first else tuple(first.shape)[-2:]
    kb,n=tuple(second.shape)[-2:][::-1] if transpose_second else tuple(second.shape)[-2:]
    assert k==kb and all(v>0 and v%32==0 for v in [m,k,n])
    mt,nt,kt=m//32,n//32,k//32
    reuse=min(mt,nt)>=8 and (mt*nt>=4096 or kt>=128)
    bm,bn=(8,8) if reuse else (2,2) if m%64==n%64==0 else (1,4) if n%128==0 else (1,1)
    tasks=((mt+bm-1)//bm)*((nt+bn-1)//bn)
    device=first.device();grid=device.compute_with_storage_grid_size()
    count=min(max(tasks,mt*kt,kt*nt) if reuse else tasks,grid.x*grid.y)
    coords=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(count)]
    physical=[device.worker_core_from_logical_core(c) for c in coords]
    ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c,c) for c in coords])
    rectangles=[]
    for y in sorted({c.y for c in physical}):
        spans=[]
        for x in sorted(c.x for c in physical if c.y==y):
            if spans and x==spans[-1][1]+1:spans[-1][1]=x
            else:spans.append([x,x])
        rectangles.extend([x0,y,x1,y,x1-x0+1] for x0,x1 in spans)
    assert {(x,y) for x0,y0,x1,y1,_ in rectangles for x in range(x0,x1+1) for y in range(y0,y1+1)}=={(c.x,c.y) for c in physical}
    topology=[len(rectangles),*[v for rectangle in rectangles for v in rectangle]]
    topology += [0]*((-len(topology))%32)
    table=ttnn.from_torch(torch.tensor([topology],dtype=torch.uint32),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
    assert len(topology)*4<=4096
    output=ttnn.empty((1,1,m,n),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
    parts=[ttnn.empty((1,1,*shape),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
        for shape in [(m,k)]*6+[(k,n)]*6]
    tensors=[first,second,output,*parts,table];accessors=[]
    for tensor in [first,second,output,parts[0],table]:accessors.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    sizes=[4096 if tensor.dtype==ttnn.float32 else 2048 for tensor in tensors[:2]]
    header=[mt,nt,kt,tasks,count,bm,bn,int(transpose_first),int(transpose_second),*sizes,len(topology)*4]
    compute=ttnn.ComputeConfigDescriptor();compute.fp32_dest_acc_en=True;compute.dst_full_sync_en=True
    compute.math_fidelity=ttnn.MathFidelity.HiFi4;compute.math_approx_mode=False
    compute.unpack_to_dest_mode=[ttnn.UnpackToDestMode.Default]*64
    for i in [0,1,8,9,10,11,20]:compute.unpack_to_dest_mode[i]=ttnn.UnpackToDestMode.UnpackToDestFp32
    source=Path(__file__).parent/'kernels/staged_bilateral_matmul'
    kernels=[ttnn.KernelDescriptor(kernel_source=str((source/(name+'.cpp')).resolve()),core_ranges=ranges,
        compile_time_args=header+([] if name=='compute' else accessors),
        runtime_args=[(c,[i,physical[0].x,physical[0].y] if name=='writer' else [i]) for i,c in enumerate(coords)],
        common_runtime_args=[t.buffer_address() for t in tensors],config=cfg)
        for name,cfg in [('reader',ttnn.ReaderConfigDescriptor()),('compute',compute),('writer',ttnn.WriterConfigDescriptor())]]
    chunk=min(kt,8)
    formats=[(0,2,first.dtype,sizes[0]),(1,2,second.dtype,sizes[1]),(2,2*chunk*bm,ttnn.bfloat16,2048),
        (5,2*chunk*bn,ttnn.bfloat16,2048),(8,bm*bn,ttnn.float32,4096),(9,8,ttnn.float32,4096),
        (10,1,ttnn.float32,4096),(11,1,ttnn.float32,4096),(18,1,ttnn.bfloat4_b,576),
        (19,1,ttnn.bfloat16,2048),(20,bm*bn,ttnn.float32,4096),(25,1,ttnn.uint32,4096)]
    formats += [(i,1,ttnn.bfloat16,2048) for i in range(26,32)]
    cbs=[ttnn.CBDescriptor(total_size=pages*size,core_ranges=ranges,format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=i,data_format=dtype,page_size=size)]) for i,pages,dtype,size in formats]
    semaphores=[ttnn.SemaphoreDescriptor(id=i,core_ranges=ranges,initial_value=0) for i in range(2)]
    ttnn.generic_op(tensors,ttnn.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=semaphores))
    return output
