"""FP32 rotated and translated spatial inertia, preserving dot accumulation order."""
from .storage import ROOT

def body_force(inertia,velocity,acceleration):
 import ttnn as tt
 device=inertia.device()
 def rows(x,n):
  x=tt.to_layout(x,tt.ROW_MAJOR_LAYOUT);return tt.reshape(tt.pad(x,[(0,0)]*(len(x.shape)-1)+[(0,16-n)],0),(x.volume()//n,16))
 inputs=[rows(inertia,10),rows(tt.permute(velocity,[1,0,2]),6),rows(tt.permute(acceleration,[1,0,2]),6)]
 out=tt.empty((1024,32),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device);grid=device.compute_with_storage_grid_size();points=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(16)];cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in points]);ra,wa=tt.RuntimeArgs(),tt.RuntimeArgs()
 for i,c in enumerate(points):ra[c.x][c.y]=[t.buffer_address() for t in inputs]+[i];wa[c.x][c.y]=[out.buffer_address(),i]
 cfg=tt.ComputeConfigDescriptor(fp32_dest_acc_en=True,math_approx_mode=False,dst_full_sync_en=True);cfg.unpack_to_dest_mode=[tt.UnpackToDestMode.UnpackToDestFp32 if i<32 else tt.UnpackToDestMode.Default for i in range(64)];kernels=[]
 for name,args,ts,config in [('reader',ra,inputs,tt.ReaderConfigDescriptor()),('writer',wa,[out],tt.WriterConfigDescriptor()),('compute',None,[],cfg)]:
  kw=dict(kernel_source=str(ROOT/f'tt_isaac/kernels/mujoco_velocity_body_force_{name}_v1.cpp'),core_ranges=cores,compile_time_args=[v for t in ts for v in tt.TensorAccessorArgs(t).get_compile_time_args()],config=config)
  if args is not None:kw['runtime_args']=args
  kernels.append(tt.KernelDescriptor(**kw))
 cbs=[tt.CBDescriptor(total_size=n*4096,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=i,data_format=tt.float32,page_size=4096)]) for i,n in ((0,22),(1,6),(2,6),(3,2),(30,3),(31,2))]
 tt.generic_op([*inputs,out],tt.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[]));return tt.permute(tt.slice(tt.reshape(out,(16,64,32)),[0,0,0],[16,54,6],[1,1,1]),[1,0,2])
