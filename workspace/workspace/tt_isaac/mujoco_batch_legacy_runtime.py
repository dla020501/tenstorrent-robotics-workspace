"""Full plane/box manifolds and compact-vertex CCD across environments."""
import numpy as np
from .storage import ROOT
KERNELS={f:f'mujoco_batch_legacy_{f}_reader.cpp' for f in ('plane','box','mesh','boxmesh')}


class DeviceBatchLegacyContacts:
    def __init__(self,device,utils,metadata,slots,family,batch_size):
        import torch,ttnn
        if family not in KERNELS or slots not in ((4,) if family=='plane' else (50,) if family=='box' else (1,4)):raise ValueError('Original family and full contact capacity required')
        shape=(16,) if family in ('plane','box') else (8192,)
        if metadata.shape[1:]!=shape or metadata.dtype!=np.uint32 or len(metadata)<1:raise ValueError('Original complete metadata required')
        if not isinstance(batch_size,int) or batch_size<1:raise ValueError('Positive batch size required')
        self.tt,self.device,self.utils=ttnn,device,utils;self.family,self.slots,self.batch_size,self.pairs=family,slots,batch_size,len(metadata)
        a=metadata.copy() if family in ('plane','box') else metadata.copy().reshape(-1,2048)
        self.metadata=ttnn.from_torch(torch.from_numpy(a),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        self.widths=[64,160,480,8] if family in ('plane','box') else [8,((slots*3+7)//8)*8,((slots*9+7)//8)*8,8]
        self.outputs=[ttnn.from_torch(torch.zeros((batch_size*self.pairs,w),dtype=d),dtype=t,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for w,d,t in zip(self.widths,[torch.float32]*3+[torch.uint32],[ttnn.float32]*3+[ttnn.uint32])]

    def __call__(self,position,rotation):
        tt=self.tt;b=self.batch_size
        if tuple(position.shape)!=(b,118,3) or tuple(rotation.shape)!=(b,118,3,3) or position.dtype!=tt.float32 or rotation.dtype!=tt.float32:raise ValueError('Complete batched FP32 geometry required')
        tensors=[tt.to_layout(position,tt.ROW_MAJOR_LAYOUT),tt.to_layout(rotation,tt.ROW_MAJOR_LAYOUT),self.metadata,*self.outputs]
        grid=self.device.compute_with_storage_grid_size();n=min(grid.x*grid.y,b*self.pairs,120);coords=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(n)]
        cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in coords]);args=tt.RuntimeArgs()
        for i,c in enumerate(coords):args[c.x][c.y]=[*[t.buffer_address() for t in tensors],i,n,self.pairs,*([self.slots] if self.family in ('mesh','boxmesh') else []),b]
        accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels'/KERNELS[self.family]),core_ranges=cores,compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb=tt.CBDescriptor(total_size=32768 if self.family in ('plane','box') else 262144,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
        values=[tt.slice(t,[0,0],[b*self.pairs,w],[1,1]) for t,w in zip(self.outputs,(self.slots,self.slots*3,self.slots*9))]
        return [tt.reshape(values[0],(b,self.pairs*self.slots)),tt.reshape(values[1],(b,self.pairs*self.slots,3)),tt.reshape(values[2],(b,self.pairs*self.slots,3,3))]
