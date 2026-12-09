"""Original complete mesh/sphere CCD on device geometry, without host readback."""
import numpy as np
from .storage import ROOT


class DeviceConvexContacts:
    def __init__(self,device,utils,metadata,slots):
        import torch,ttnn
        if slots not in (1,4) or metadata.shape[1:]!=(8192,):raise ValueError('Original one/four slot convex group required')
        self.device,self.utils,self.tt,self.slots=device,utils,ttnn,slots;self.pairs=len(metadata)
        self.metadata=ttnn.from_torch(torch.from_numpy(metadata.copy().reshape(-1,2048)),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        self.widths=[8,((slots*3+7)//8)*8,((slots*9+7)//8)*8,8]
        self.outputs=[ttnn.from_torch(torch.zeros((self.pairs,width),dtype=dtype),dtype=tdtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            for width,dtype,tdtype in zip(self.widths,[torch.float32]*3+[torch.uint32],[ttnn.float32]*3+[ttnn.uint32])]

    def __call__(self,position,rotation):
        tt=self.tt
        if tuple(position.shape)!=(118,3) or tuple(rotation.shape)!=(118,3,3) or position.dtype!=tt.float32 or rotation.dtype!=tt.float32:
            raise ValueError('Preserve full native FP32 geometry arrays')
        position=tt.to_layout(position,tt.ROW_MAJOR_LAYOUT);rotation=tt.to_layout(rotation,tt.ROW_MAJOR_LAYOUT)
        tensors=[position,rotation,self.metadata,*self.outputs]
        grid=self.device.compute_with_storage_grid_size();n=min(grid.x*grid.y,self.pairs,120)
        coords=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(n)];cores=tt.CoreRangeSet([tt.CoreRange(p,p) for p in coords]);args=tt.RuntimeArgs()
        for i,p in enumerate(coords):args[p.x][p.y]=[t.buffer_address() for t in tensors]+[i,n,self.pairs,self.slots]
        accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_nativeccd_box_geometry_reader.cpp'),core_ranges=cores,
            compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb=tt.CBDescriptor(total_size=262144,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
        values=[tt.slice(t,[0,0],[self.pairs,width],[1,1]) for t,width in zip(self.outputs,(self.slots,self.slots*3,self.slots*9))]
        return [tt.reshape(values[0],(self.pairs*self.slots,)),tt.reshape(values[1],(self.pairs*self.slots,3)),tt.reshape(values[2],(self.pairs*self.slots,3,3))]
