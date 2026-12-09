"""Full-FP32 tile and row halving reductions with no CPU physics readback."""
from .storage import ROOT


def exact_reduce(value,selected=0):
    import ttnn as tt
    if len(value.shape)!=2 or value.dtype!=tt.float32 or value.layout!=tt.TILE_LAYOUT:raise ValueError('Tiled FP32 matrix required')
    rows,width=map(int,value.shape)
    if not 32<=width<=256 or width&(width-1):raise ValueError('Power-of-two width 32..256 required')
    device=value.device()
    if device.arch()!=tt.Arch.BLACKHOLE:raise ValueError('Blackhole SFPU replay required')
    grid=device.compute_with_storage_grid_size();blocks=(rows+31)//32;count=min(blocks,grid.x*grid.y);tiles=width//32
    coords=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(count)];cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in coords])
    output=tt.empty((rows,1),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device,memory_config=tt.DRAM_MEMORY_CONFIG)
    reader,writer,compute=tt.RuntimeArgs(),tt.RuntimeArgs(),tt.RuntimeArgs()
    for i,c in enumerate(coords):
        begin,end=blocks*i//count,blocks*(i+1)//count
        reader[c.x][c.y]=[value.buffer_address(),begin,end,tiles];writer[c.x][c.y]=[output.buffer_address(),begin,end];compute[c.x][c.y]=[end-begin]
    cfg=tt.ComputeConfigDescriptor(fp32_dest_acc_en=True,math_approx_mode=False,dst_full_sync_en=True)
    cfg.unpack_to_dest_mode=[tt.UnpackToDestMode.UnpackToDestFp32]+[tt.UnpackToDestMode.Default]*63
    root=ROOT/'tt_isaac/kernels'
    kernels=[tt.KernelDescriptor(kernel_source=str(root/'mujoco_exact_sfpu_reduce_reader.cpp'),core_ranges=cores,compile_time_args=tt.TensorAccessorArgs(value).get_compile_time_args(),runtime_args=reader,config=tt.ReaderConfigDescriptor()),tt.KernelDescriptor(kernel_source=str(root/'mujoco_exact_sfpu_reduce_writer.cpp'),core_ranges=cores,compile_time_args=tt.TensorAccessorArgs(output).get_compile_time_args(),runtime_args=writer,config=tt.WriterConfigDescriptor()),tt.KernelDescriptor(kernel_source=str(root/'mujoco_exact_sfpu_reduce_probe_compute.cpp'),core_ranges=cores,compile_time_args=[tiles,selected],runtime_args=compute,config=cfg)]
    cbs=[tt.CBDescriptor(total_size=size*4096,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=index,data_format=tt.float32,page_size=4096)]) for index,size in ((0,tiles),(16,1))]
    tt.generic_op([value,output],tt.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[]));return output
