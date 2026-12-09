"""Device DD triangular substitutions, fixed16x54 SPD diagnostic path."""
from .storage import ROOT
class Solve:
 def __init__(self,device,factor,rhs):
  import ttnn as tt
  self.tt,self.device,self.factor,self.rhs=tt,device,factor,rhs;self.outputs=[tt.empty((16,64),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device) for _ in range(2)]
 def step(self,inputs,outputs,pivot,back):
  tt=self.tt;grid=self.device.compute_with_storage_grid_size();points=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(16)];cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in points]);reader,writer=tt.RuntimeArgs(),tt.RuntimeArgs()
  for env,c in enumerate(points):reader[c.x][c.y]=[t.buffer_address() for t in inputs]+[env];writer[c.x][c.y]=[t.buffer_address() for t in outputs]+[env]
  cfg=tt.ComputeConfigDescriptor(fp32_dest_acc_en=True,math_approx_mode=False,dst_full_sync_en=True);cfg.unpack_to_dest_mode=[tt.UnpackToDestMode.UnpackToDestFp32 if i<32 else tt.UnpackToDestMode.Default for i in range(64)]
  root=ROOT/'tt_isaac/kernels';access=lambda ts:[v for t in ts for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
  kernels=[tt.KernelDescriptor(kernel_source=str(root/'mujoco_dd_triangular_parallel_reader_v1.cpp'),core_ranges=cores,compile_time_args=access(inputs),runtime_args=reader,config=tt.ReaderConfigDescriptor()),tt.KernelDescriptor(kernel_source=str(root/'mujoco_dd_triangular_parallel_writer_v1.cpp'),core_ranges=cores,compile_time_args=access(outputs),runtime_args=writer,config=tt.WriterConfigDescriptor()),tt.KernelDescriptor(kernel_source=str(root/'mujoco_dd_triangular_parallel_compute_v1.cpp'),core_ranges=cores,config=cfg)]
  cbs=[tt.CBDescriptor(total_size=(12 if i==0 else 9 if i==30 else 1 if i==31 else 2)*4096,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=i,data_format=tt.float32,page_size=4096)]) for i in range(32)]
  tt.generic_op([*inputs,*outputs],tt.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[tt.SemaphoreDescriptor(id=0,core_ranges=cores,initial_value=0)]))
 def __call__(self):
  tt=self.tt;rhs=[tt.reshape(tt.to_layout(t,tt.ROW_MAJOR_LAYOUT),(16,64)) for t in self.rhs]
  self.step([*self.factor,*rhs],self.outputs,0,0)
  return self.outputs
