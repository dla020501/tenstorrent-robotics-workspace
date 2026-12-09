"""One54-pivot program, four cooperating L1-resident cores per environment."""
from .storage import ROOT
class Factor:
 def __init__(self,device,inputs):
  import ttnn as tt
  self.tt,self.device,self.inputs=tt,device,inputs;assert len(inputs)==2 and tuple(inputs[0].shape)==(864,128)
  self.outputs=[tt.empty((1024,64),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for _ in range(2)]
  self.status=tt.empty((16,8),dtype=tt.uint32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
 def __call__(self):
  tt=self.tt;grid=self.device.compute_with_storage_grid_size();assert grid.x*grid.y>=64
  points=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(64)];cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in points]);reader,writer=tt.RuntimeArgs(),tt.RuntimeArgs()
  for i,c in enumerate(points):
   peers=[self.device.worker_core_from_logical_core(v) for v in points[i//4*4:i//4*4+4]];suffix=[i,*[v for p in peers for v in (p.x,p.y)]];reader[c.x][c.y]=[t.buffer_address() for t in self.inputs]+suffix;writer[c.x][c.y]=[t.buffer_address() for t in [*self.outputs,self.status]]+suffix
  cfg=tt.ComputeConfigDescriptor(fp32_dest_acc_en=True,math_approx_mode=False,dst_full_sync_en=True);cfg.unpack_to_dest_mode=[tt.UnpackToDestMode.UnpackToDestFp32 if i<32 else tt.UnpackToDestMode.Default for i in range(64)]
  root=ROOT/'tt_isaac/kernels';access=lambda ts:[v for t in ts for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
  kernels=[tt.KernelDescriptor(kernel_source=str(root/'mujoco_dd_factor_group_reader_v28.cpp'),compiler_include_paths=[str(root)],core_ranges=cores,compile_time_args=access(self.inputs),runtime_args=reader,config=tt.ReaderConfigDescriptor()),tt.KernelDescriptor(kernel_source=str(root/'mujoco_dd_factor_column_dma_writer_v1.cpp'),core_ranges=cores,compile_time_args=access([*self.outputs,self.status]),runtime_args=writer,config=tt.WriterConfigDescriptor())]
  for lane in range(4):
   group=tt.CoreRangeSet([tt.CoreRange(c,c) for c in points[lane::4]]);kernels.append(tt.KernelDescriptor(kernel_source=str(root/'mujoco_dd_factor_group_compute_v28.cpp'),core_ranges=group,compile_time_args=[lane],config=cfg))
  cbs=[tt.CBDescriptor(total_size=(6 if i==0 else 16 if i==30 else 1 if i==31 else 2)*4096,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=i,data_format=tt.float32,page_size=4096)]) for i in range(32)]
  tt.generic_op([*self.inputs,*self.outputs,self.status],tt.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[tt.SemaphoreDescriptor(id=i,core_ranges=cores,initial_value=0) for i in range(3)]));return self.outputs
