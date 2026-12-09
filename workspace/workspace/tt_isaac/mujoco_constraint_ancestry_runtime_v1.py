"""Exact fixed-model body ancestry mask for each selected geometry."""
from .storage import ROOT

def ancestry(geometry, side):
 import ttnn as tt
 assert tuple(geometry.shape)==(16,64,2) and geometry.dtype==tt.int32 and side in (0,1)
 device=geometry.device();g=tt.reshape(tt.pad(tt.to_layout(geometry,tt.ROW_MAJOR_LAYOUT),[(0,0),(0,0),(0,14)],0),(1024,16));out=tt.empty((1024,64),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device)
 grid=device.compute_with_storage_grid_size();points=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(16)];cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in points]);ts=[g,out];args=tt.RuntimeArgs()
 for i,c in enumerate(points):args[c.x][c.y]=[t.buffer_address() for t in ts]+[i,side]
 kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_constraint_ancestry_reader_v1.cpp'),core_ranges=cores,compile_time_args=[x for t in ts for x in tt.TensorAccessorArgs(t).get_compile_time_args()],runtime_args=args,config=tt.ReaderConfigDescriptor())
 cb=tt.CBDescriptor(total_size=24576,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
 tt.generic_op(ts,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]));return tt.reshape(tt.slice(out,[0,0],[1024,54],[1,1]),(16,64,1,54,1))
