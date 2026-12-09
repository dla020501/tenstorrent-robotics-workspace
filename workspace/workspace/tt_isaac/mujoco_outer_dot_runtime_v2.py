"""FP32 outer-row dot products without materializing broadcast products."""
from .storage import ROOT


def outer_dot(left,right):
    import ttnn as tt
    if len(left.shape)!=3 or len(right.shape)!=3 or left.dtype!=tt.float32 or right.dtype!=tt.float32:raise ValueError('Two FP32 [batch,rows,width] inputs required')
    b,m,k=map(int,left.shape);br,n,kr=map(int,right.shape)
    if b!=br or k!=kr or min(b,m,n,k)<1 or k>256:raise ValueError('Matching batch/width with 1..256 columns required')
    device=left.device()
    if device.arch()!=tt.Arch.BLACKHOLE:raise ValueError('Blackhole required')
    left=tt.to_layout(left,tt.TILE_LAYOUT);right=tt.to_layout(right,tt.TILE_LAYOUT)
    width=max(32,1<<(k-1).bit_length());tiles=width//32;rows=b*m*((n+31)//32)*32;blocks=rows//32;grid=device.compute_with_storage_grid_size();count=min(blocks,grid.x*grid.y)
    coords=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(count)];cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in coords]);output=tt.empty((rows,1),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device,memory_config=tt.DRAM_MEMORY_CONFIG)
    reader,writer,compute=tt.RuntimeArgs(),tt.RuntimeArgs(),tt.RuntimeArgs()
    for i,c in enumerate(coords):
        begin,end=blocks*i//count,blocks*(i+1)//count
        reader[c.x][c.y]=[left.buffer_address(),right.buffer_address(),begin,end,b,m,n,k,tiles];writer[c.x][c.y]=[output.buffer_address(),begin,end];compute[c.x][c.y]=[end-begin]
    cfg=tt.ComputeConfigDescriptor(fp32_dest_acc_en=True,math_approx_mode=False,dst_full_sync_en=True)
    cfg.unpack_to_dest_mode=[tt.UnpackToDestMode.UnpackToDestFp32]*2+[tt.UnpackToDestMode.Default]*62
    root=ROOT/'tt_isaac/kernels';accessors=[*tt.TensorAccessorArgs(left).get_compile_time_args(),*tt.TensorAccessorArgs(right).get_compile_time_args()]
    kernels=[tt.KernelDescriptor(kernel_source=str(root/'mujoco_outer_dot_reader_v2.cpp'),core_ranges=cores,compile_time_args=accessors,runtime_args=reader,config=tt.ReaderConfigDescriptor()),tt.KernelDescriptor(kernel_source=str(root/'mujoco_exact_sfpu_reduce_writer.cpp'),core_ranges=cores,compile_time_args=tt.TensorAccessorArgs(output).get_compile_time_args(),runtime_args=writer,config=tt.WriterConfigDescriptor()),tt.KernelDescriptor(kernel_source=str(root/'mujoco_outer_dot_compute_v2.cpp'),core_ranges=cores,compile_time_args=[tiles],runtime_args=compute,config=cfg)]
    cbs=[tt.CBDescriptor(total_size=size*4096,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=index,data_format=tt.float32,page_size=4096)]) for index,size in ((0,tiles),(1,tiles),(16,1))]
    tt.generic_op([left,right,output],tt.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[]))
    output=tt.reshape(output,(b,m,((n+31)//32)*32))
    output=tt.slice(output,[0,0,0],[b,m,n],[1,1,1])
    return tt.reshape(output,(b*m*n,1))
