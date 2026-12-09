"""Convert raw direction to two-FP32 tiled vectors across sixteen device cores."""
from .storage import ROOT
class Convert:
 def __init__(self,device,raw):
  import ttnn as tt
  self.tt,self.device,self.raw=tt,device,raw
  self.outputs=[tt.empty((32,64),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for _ in range(2)]
 def __call__(self):
  tt=self.tt;tensors=[self.raw,*self.outputs];grid=self.device.compute_with_storage_grid_size();points=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(16)];cores=tt.CoreRangeSet([tt.CoreRange(p,p) for p in points]);args=tt.RuntimeArgs()
  for env,c in enumerate(points):args[c.x][c.y]=[*[t.buffer_address() for t in tensors],env]
  kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_dd_direction_tiles_reader_v1.cpp'),core_ranges=cores,compile_time_args=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()],runtime_args=args,config=tt.ReaderConfigDescriptor())
  cb=tt.CBDescriptor(total_size=4096,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
  tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
