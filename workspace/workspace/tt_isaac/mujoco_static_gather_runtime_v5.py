"""Direct original-row selection for proven one-hot reductions."""
from .storage import ROOT

def gather(value,indices):
 import ttnn as tt
 assert len(value.shape) in (3,4) and all(int(x)==1 for x in tuple(value.shape)[:-2]) and int(value.shape[-2])==54 and value.dtype==tt.float32
 width=int(value.shape[-1]);assert width in (16,48,96,144) and all(isinstance(i,int) and 0<=i<54 for i in indices)
 device=value.device();source=tt.to_layout(value,tt.TILE_LAYOUT);rows=len(indices)*width;output=tt.empty((rows,1),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device)
 grid=device.compute_with_storage_grid_size();count=min((rows+31)//32,grid.x*grid.y);points=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(count)];cores=tt.CoreRangeSet([tt.CoreRange(p,p) for p in points]);args=tt.RuntimeArgs();tensors=[source,output]
 for i,c in enumerate(points):args[c.x][c.y]=[source.buffer_address(),output.buffer_address(),i,count,width,len(indices),*indices]
 kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_static_gather_reader_v3.cpp'),core_ranges=cores,compile_time_args=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()],runtime_args=args,config=tt.ReaderConfigDescriptor())
 cb=tt.CBDescriptor(total_size=8192,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
 tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]));return output
