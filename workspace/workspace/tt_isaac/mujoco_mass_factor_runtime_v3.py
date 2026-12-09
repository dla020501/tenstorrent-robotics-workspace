"""Persistent 54-pivot FP32 mass factorization, one core per environment."""
from .storage import ROOT
class Factor:
 def __init__(self,device):
  import ttnn as tt
  self.tt,self.device=tt,device
  self.output=tt.empty((1024,64),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device)
 def __call__(self,mass):
  tt=self.tt;assert tuple(mass.shape)==(16,54,54) and mass.dtype==tt.float32
  value=tt.reshape(tt.pad(tt.permute(tt.to_layout(mass,tt.TILE_LAYOUT),[0,2,1]),[(0,0),(0,10),(0,10)],0.),(1024,64))
  grid=self.device.compute_with_storage_grid_size();points=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(16)];cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in points]);ra,wa=tt.RuntimeArgs(),tt.RuntimeArgs()
  for i,c in enumerate(points):ra[c.x][c.y]=[value.buffer_address(),i];wa[c.x][c.y]=[self.output.buffer_address(),i]
  cfg=tt.ComputeConfigDescriptor(fp32_dest_acc_en=True,math_approx_mode=False,dst_full_sync_en=True);cfg.unpack_to_dest_mode=[tt.UnpackToDestMode.UnpackToDestFp32 if i<32 else tt.UnpackToDestMode.Default for i in range(64)]
  kernels=[]
  for name,args,ts,config in [('reader',ra,[value],tt.ReaderConfigDescriptor()),('writer',wa,[self.output],tt.WriterConfigDescriptor()),('compute',None,[],cfg)]:
   kw=dict(kernel_source=str(ROOT/f'tt_isaac/kernels/mujoco_mass_factor_{name}_v3.cpp'),core_ranges=cores,compile_time_args=[v for t in ts for v in tt.TensorAccessorArgs(t).get_compile_time_args()],config=config)
   if args is not None:kw['runtime_args']=args
   kernels.append(tt.KernelDescriptor(**kw))
  cbs=[tt.CBDescriptor(total_size=n*4096,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=i,data_format=tt.float32,page_size=4096)]) for i,n in ((0,3),(1,1),(30,9))]
  tt.generic_op([value,self.output],tt.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[tt.SemaphoreDescriptor(id=0,core_ranges=cores,initial_value=0)]))
  return tt.slice(tt.reshape(self.output,(16,64,64)),[0,0,0],[16,54,54],[1,1,1])
