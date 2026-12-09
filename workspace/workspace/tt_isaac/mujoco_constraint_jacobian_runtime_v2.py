"""Fused FP32 contact Jacobian with tiled dof columns and contact/frame rows."""
from .storage import ROOT

def jacobian(root,cdof,pos,frame,geom,active):
 import ttnn as tt
 device=root.device()
 def rows(x,n):
  x=tt.to_layout(x,tt.ROW_MAJOR_LAYOUT);return tt.reshape(tt.pad(x,[(0,0)]*(len(x.shape)-1)+[(0,16-n)],0),(x.volume()//n,16))
 inputs=[rows(root,3),rows(cdof,6),rows(pos,3),rows(frame,3),rows(geom,2),tt.reshape(tt.to_layout(active,tt.ROW_MAJOR_LAYOUT),(16,64))]
 out=tt.empty((3072,64),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device)
 grid=device.compute_with_storage_grid_size();points=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(64)];cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in points]);ra,wa=tt.RuntimeArgs(),tt.RuntimeArgs()
 for i,c in enumerate(points):ra[c.x][c.y]=[t.buffer_address() for t in inputs]+[i];wa[c.x][c.y]=[out.buffer_address(),i]
 cfg=tt.ComputeConfigDescriptor(fp32_dest_acc_en=True,math_approx_mode=False,dst_full_sync_en=True);cfg.unpack_to_dest_mode=[tt.UnpackToDestMode.UnpackToDestFp32 if i<32 else tt.UnpackToDestMode.Default for i in range(64)]
 kernels=[]
 for name,args,ts,config in [('reader',ra,inputs,tt.ReaderConfigDescriptor()),('writer',wa,[out],tt.WriterConfigDescriptor()),('compute',None,[],cfg)]:
  version=1 if name=='writer' else 2
  kw=dict(kernel_source=str(ROOT/f'tt_isaac/kernels/mujoco_constraint_jacobian_{name}_v{version}.cpp'),core_ranges=cores,compile_time_args=[v for t in ts for v in tt.TensorAccessorArgs(t).get_compile_time_args()],config=config)
  if args is not None:kw['runtime_args']=args
  kernels.append(tt.KernelDescriptor(**kw))
 cbs=[tt.CBDescriptor(total_size=n*4096,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=i,data_format=tt.float32,page_size=4096)]) for i,n in ((0,44),(1,3),(2,2),(30,8))]
 tt.generic_op([*inputs,out],tt.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[]))
 return tt.reshape(tt.slice(out,[0,0],[3072,54],[1,1]),(16,192,54))
