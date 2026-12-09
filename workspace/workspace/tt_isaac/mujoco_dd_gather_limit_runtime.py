"""Native SFPU two-FP32 identity/add/product probe, separate from physics."""
from .storage import ROOT
class Probe:
 def __init__(self,device,inputs):
  import ttnn as tt
  self.tt,self.device,self.inputs=tt,device,inputs
  assert len(inputs)==6 and all(tuple(x.shape)==(16,256) for x in inputs)
  self.outputs=[tt.empty((1664,32),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for _ in range(2)]
 def __call__(self,operation):
  tt=self.tt;inputs=self.inputs;grid=self.device.compute_with_storage_grid_size();count=52
  assert count<=grid.x*grid.y
  points=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(count)];cores=tt.CoreRangeSet([tt.CoreRange(p,p) for p in points]);reader,writer=tt.RuntimeArgs(),tt.RuntimeArgs()
  for i,p in enumerate(points):
   reader[p.x][p.y]=[t.buffer_address() for t in inputs]+[i];writer[p.x][p.y]=[t.buffer_address() for t in self.outputs]+[i]
  cfg=tt.ComputeConfigDescriptor(fp32_dest_acc_en=True,math_approx_mode=False,dst_full_sync_en=True)
  cfg.unpack_to_dest_mode=[tt.UnpackToDestMode.UnpackToDestFp32 if i<32 else tt.UnpackToDestMode.Default for i in range(64)]
  root=ROOT/'tt_isaac/kernels';access=lambda ts:[v for t in ts for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
  kernels=[tt.KernelDescriptor(kernel_source=str(root/'mujoco_dd_gather_limit_reader.cpp'),core_ranges=cores,compile_time_args=access(inputs),runtime_args=reader,config=tt.ReaderConfigDescriptor()),tt.KernelDescriptor(kernel_source=str(root/'mujoco_dd_limit_writer.cpp'),core_ranges=cores,compile_time_args=access(self.outputs),runtime_args=writer,config=tt.WriterConfigDescriptor()),tt.KernelDescriptor(kernel_source=str(root/'mujoco_dd_limit_compute_v1.cpp'),core_ranges=cores,compile_time_args=[operation],config=cfg)]
  cbs=[tt.CBDescriptor(total_size=24*4096 if i==30 else 10*4096 if i==0 else 4096 if i==31 else 8192,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=i,data_format=tt.float32,page_size=4096)]) for i in range(32)]
  tt.generic_op([*inputs,*self.outputs],tt.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[]));return self.outputs
