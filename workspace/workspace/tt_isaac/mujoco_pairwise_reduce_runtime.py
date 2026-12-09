"""Exact-order FP32 column sum on device RISC cores; no CPU physics/readback."""
from .storage import ROOT


def pairwise_reduce(value):
    import ttnn as tt
    if len(value.shape)!=2 or value.dtype!=tt.float32:raise ValueError('Two-dimensional FP32 input required')
    rows,width=map(int,value.shape)
    if width<32 or width>1024 or width&(width-1):raise ValueError('Power-of-two width 32..1024 required')
    device=value.device();grid=device.compute_with_storage_grid_size();count=min(rows,grid.x*grid.y)
    source=tt.to_layout(value,tt.ROW_MAJOR_LAYOUT)
    output=tt.empty((rows,32),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device,memory_config=tt.DRAM_MEMORY_CONFIG)
    coords=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(count)]
    cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in coords]);args=tt.RuntimeArgs();tensors=[source,output]
    for i,c in enumerate(coords):args[c.x][c.y]=[source.buffer_address(),output.buffer_address(),rows*i//count,rows*(i+1)//count,width]
    accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
    kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_pairwise_reduce_reader.cpp'),core_ranges=cores,compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
    cb=tt.CBDescriptor(total_size=8192,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=8192)])
    tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
    return tt.to_layout(tt.slice(output,[0,0],[rows,1],[1,1]),value.layout)
