"""Separate64-value column normalization and tiled DD rank-one updates."""
from .storage import ROOT
class Factor:
 def __init__(self,device,inputs):
  import ttnn as tt
  self.tt,self.device,self.inputs=tt,device,inputs
  assert len(inputs)==2 and tuple(inputs[0].shape)==(1024,64)
  self.buffers=[[tt.empty_like(t) for t in inputs] for _ in range(2)];self.outputs=self.buffers[1]
  self.column=[tt.empty((16,64),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device) for _ in range(2)]
 def step(self,phase,inputs,outputs,pivot):
  tt=self.tt;count=16 if phase=='column' else 64;grid=self.device.compute_with_storage_grid_size();points=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(count)];assert grid.x*grid.y>=64
  cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in points]);reader,writer=tt.RuntimeArgs(),tt.RuntimeArgs()
  for i,c in enumerate(points):reader[c.x][c.y]=[t.buffer_address() for t in inputs]+[i,pivot];writer[c.x][c.y]=[t.buffer_address() for t in outputs]+[i,pivot]
  cfg=tt.ComputeConfigDescriptor(fp32_dest_acc_en=True,math_approx_mode=False,dst_full_sync_en=True);cfg.unpack_to_dest_mode=[tt.UnpackToDestMode.UnpackToDestFp32 if i<32 else tt.UnpackToDestMode.Default for i in range(64)]
  version=1 if phase=='column' else 2;root=ROOT/'tt_isaac/kernels';access=lambda ts:[v for t in ts for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
  kernels=[tt.KernelDescriptor(kernel_source=str(root/f'mujoco_dd_factor_split_{phase}_gather_v{version}.cpp'),core_ranges=cores,compile_time_args=access(inputs),runtime_args=reader,config=tt.ReaderConfigDescriptor()),tt.KernelDescriptor(kernel_source=str(root/f'mujoco_dd_factor_split_{phase}_writer_v{version}.cpp'),core_ranges=cores,compile_time_args=access(outputs),runtime_args=writer,config=tt.WriterConfigDescriptor()),tt.KernelDescriptor(kernel_source=str(root/f'mujoco_dd_factor_split_{phase}_compute_v{version}.cpp'),core_ranges=cores,config=cfg)]
  nin,scratch=(6,8) if phase=='column' else (6,3)
  cbs=[tt.CBDescriptor(total_size=(nin if i==0 else scratch if i==30 else 1 if i==31 else 2)*4096,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=i,data_format=tt.float32,page_size=4096)]) for i in range(32)]
  tt.generic_op([*inputs,*outputs],tt.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[]))
 def __call__(self):
  inputs=self.inputs
  for pivot in range(54):
   self.step('column',inputs,self.column,pivot);out=self.buffers[pivot%2];self.step('rank',[*inputs,*self.column],out,pivot);inputs=out
  return self.outputs
