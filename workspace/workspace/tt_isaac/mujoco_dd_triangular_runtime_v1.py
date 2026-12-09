"""Device DD triangular substitutions, fixed16x54 SPD diagnostic path."""
from .storage import ROOT
class Solve:
 def __init__(self,device,factor,rhs):
  import ttnn as tt
  self.tt,self.device,self.factor,self.rhs=tt,device,factor,rhs;self.buffers=[[tt.empty_like(t) for t in rhs] for _ in range(2)];self.outputs=self.buffers[1]
 def step(self,inputs,outputs,pivot,back):
  tt=self.tt;cores=tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0,0),tt.CoreCoord(0,0))]);reader,writer=tt.RuntimeArgs(),tt.RuntimeArgs();reader[0][0]=[t.buffer_address() for t in inputs]+[pivot,back];writer[0][0]=[t.buffer_address() for t in outputs]+[0]
  cfg=tt.ComputeConfigDescriptor(fp32_dest_acc_en=True,math_approx_mode=False,dst_full_sync_en=True);cfg.unpack_to_dest_mode=[tt.UnpackToDestMode.UnpackToDestFp32 if i<32 else tt.UnpackToDestMode.Default for i in range(64)]
  root=ROOT/'tt_isaac/kernels';access=lambda ts:[v for t in ts for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
  kernels=[tt.KernelDescriptor(kernel_source=str(root/'mujoco_dd_triangular_gather_reader_v1.cpp'),core_ranges=cores,compile_time_args=access(inputs),runtime_args=reader,config=tt.ReaderConfigDescriptor()),tt.KernelDescriptor(kernel_source=str(root/'mujoco_dd_triangular_writer_v1.cpp'),core_ranges=cores,compile_time_args=access(outputs),runtime_args=writer,config=tt.WriterConfigDescriptor()),tt.KernelDescriptor(kernel_source=str(root/'mujoco_dd_triangular_compute_v1.cpp'),core_ranges=cores,config=cfg)]
  cbs=[tt.CBDescriptor(total_size=(12 if i==0 else 130 if i==30 else 1 if i==31 else 2)*4096,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=i,data_format=tt.float32,page_size=4096)]) for i in range(32)]
  tt.generic_op([*inputs,*outputs],tt.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[]))
 def __call__(self):
  rhs=self.rhs
  for step in range(108):
   back=int(step>=54);pivot=107-step if back else step;output=self.buffers[step%2];self.step([*self.factor,*rhs],output,pivot,back);rhs=output
  return self.outputs
