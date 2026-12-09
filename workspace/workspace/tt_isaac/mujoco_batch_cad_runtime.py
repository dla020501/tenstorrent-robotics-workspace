"""Original mesh contact equations across independent environments and pairs."""
import numpy as np
from .storage import ROOT
from .mujoco_nativeccd_noc_runtime import DeviceConvexContacts
KERNELS={name:f'mujoco_batch_{name}_geometry_reader.cpp' for name in ('plane','additional','convex')}


class DeviceBatchCADContacts(DeviceConvexContacts):
    def __init__(self,device,utils,metadata,vertices,slots,family,batch_size,vertices_tensor=None):
        if family not in KERNELS or (family=='plane' and slots!=4):raise ValueError('Original CAD family/slot layout required')
        if not isinstance(batch_size,int) or batch_size<1:raise ValueError('Positive batch size required')
        self.family,self.batch_size=family,batch_size
        super().__init__(device,utils,metadata,vertices,slots,vertices_tensor)
        import torch
        tt=self.tt
        self.outputs=[tt.from_torch(torch.zeros((batch_size*self.pairs,w),dtype=d),dtype=t,layout=tt.ROW_MAJOR_LAYOUT,device=device) for w,d,t in zip(self.widths,[torch.float32]*3+[torch.uint32],[tt.float32]*3+[tt.uint32])]

    def __call__(self,position,rotation):
        tt=self.tt;b=self.batch_size
        if tuple(position.shape)!=(b,118,3) or tuple(rotation.shape)!=(b,118,3,3) or position.dtype!=tt.float32 or rotation.dtype!=tt.float32:raise ValueError('Complete batched original geometry required')
        tensors=[tt.to_layout(position,tt.ROW_MAJOR_LAYOUT),tt.to_layout(rotation,tt.ROW_MAJOR_LAYOUT),self.metadata,self.vertices,*self.outputs]
        grid=self.device.compute_with_storage_grid_size();n=min(grid.x*grid.y,b*self.pairs,120)
        coords=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(n)];cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in coords]);args=tt.RuntimeArgs()
        for i,c in enumerate(coords):args[c.x][c.y]=[*[t.buffer_address() for t in tensors],i,n,self.pairs,self.slots,self.total,b]
        accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels'/KERNELS[self.family]),core_ranges=cores,compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb=tt.CBDescriptor(total_size=262144,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
        values=[tt.slice(t,[0,0],[b*self.pairs,w],[1,1]) for t,w in zip(self.outputs,(self.slots,self.slots*3,self.slots*9))]
        return [tt.reshape(values[0],(b,self.pairs*self.slots)),tt.reshape(values[1],(b,self.pairs*self.slots,3)),tt.reshape(values[2],(b,self.pairs*self.slots,3,3))]
