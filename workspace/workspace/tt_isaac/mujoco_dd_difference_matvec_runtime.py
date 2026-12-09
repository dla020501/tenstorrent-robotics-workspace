"""Native SFPU two-FP32 identity/add/product probe, separate from physics."""
from .storage import ROOT
class Probe:
 def __init__(self,device,inputs):
  import ttnn as tt
  self.tt,self.device,self.inputs=tt,device,inputs
  assert all(tuple(v.shape)==(16,64) and v.dtype==tt.float32 and v.layout==tt.ROW_MAJOR_LAYOUT for v in inputs[2:])
  assert len(inputs)==4
  assert inputs[0].shape[0] in (3648,864)
  self.rows_per_env=inputs[0].shape[0]//16
  assert inputs[0].shape[-1]==64 and inputs[0].shape[0]%32==0
  self.outputs=[tt.empty((inputs[0].shape[0],1),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for _ in range(2)]
 def __call__(self,operation):
  tt=self.tt;inputs=self.inputs;grid=self.device.compute_with_storage_grid_size();count=inputs[0].volume()//2048
  assert count<=grid.x*grid.y
  points=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(count)];cores=tt.CoreRangeSet([tt.CoreRange(p,p) for p in points]);reader,writer=tt.RuntimeArgs(),tt.RuntimeArgs()
  for i,p in enumerate(points):
   reader[p.x][p.y]=[t.buffer_address() for t in inputs]+[i,self.rows_per_env];writer[p.x][p.y]=[t.buffer_address() for t in self.outputs]+[i]
  cfg=tt.ComputeConfigDescriptor(fp32_dest_acc_en=True,math_approx_mode=False,dst_full_sync_en=True)
  cfg.unpack_to_dest_mode=[tt.UnpackToDestMode.UnpackToDestFp32 if i<4 or i in (18,19) else tt.UnpackToDestMode.Default for i in range(64)]
  root=ROOT/'tt_isaac/kernels';access=lambda ts:[v for t in ts for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
  kernels=[tt.KernelDescriptor(kernel_source=str(root/'mujoco_dd_difference_matvec_reader.cpp'),core_ranges=cores,compile_time_args=access(inputs),runtime_args=reader,config=tt.ReaderConfigDescriptor()),tt.KernelDescriptor(kernel_source=str(root/'mujoco_dd_probe_writer.cpp'),core_ranges=cores,compile_time_args=access(self.outputs),runtime_args=writer,config=tt.WriterConfigDescriptor()),tt.KernelDescriptor(kernel_source=str(root/'mujoco_dd_dot_compute_v2.cpp'),core_ranges=cores,compile_time_args=[operation],config=cfg)]
  cbs=[tt.CBDescriptor(total_size=8192 if i in (0,1,2,3,4,5,6,7,18,19) else 4096,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=i,data_format=tt.float32,page_size=4096)]) for i in (0,1,2,3,4,5,6,7,16,17,18,19)]
  tt.generic_op([*inputs,*self.outputs],tt.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[]));return self.outputs
