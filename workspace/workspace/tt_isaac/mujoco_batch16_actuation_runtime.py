"""Nominal original fixed-gain affine-bias actuation in device FP64."""
from .storage import ROOT
import numpy as np


class DeviceBatchActuation:
    def __init__(self,device,utils,real,flags,batch_size):
        import torch,ttnn
        self.tt,self.device,self.utils=ttnn,device,utils
        self.b=batch_size
        if not 1<=batch_size<=device.compute_with_storage_grid_size().x*device.compute_with_storage_grid_size().y:raise ValueError("One core per environment required")
        def upload(v,dtype):return ttnn.from_torch(torch.from_numpy(v.copy()),dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        assert real.shape==(512,) and real.dtype==np.float64 and flags.shape==(128,) and flags.dtype==np.int32
        self.real=upload(real.view('uint32').reshape(1,1024),ttnn.uint32);self.flags=upload(flags.reshape(1,128),ttnn.int32)
        self.force=upload(np.zeros((self.b,64),dtype='float32'),ttnn.float32);self.generalized=upload(np.zeros((self.b,64),dtype='float32'),ttnn.float32)
        grid=device.compute_with_storage_grid_size();self.cores=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(self.b)]

    def __call__(self,ctrl,length,velocity,moment):
        tt=self.tt;values=[]
        for v,shape in zip((ctrl,length,velocity,moment),((self.b,36),(self.b,36),(self.b,36),(self.b,36,54)),strict=True):
            if tuple(v.shape)!=shape or v.dtype!=tt.float32:raise ValueError('Original complete actuation input required')
            v=tt.reshape(tt.to_layout(v,tt.ROW_MAJOR_LAYOUT),(-1,shape[-1]));values.append(tt.pad(v,[(0,0),(0,64-shape[-1])],0.))
        tensors=[*values,self.real,self.flags,self.force,self.generalized];cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in self.cores]);args=tt.RuntimeArgs()
        for e,c in enumerate(self.cores):args[c.x][c.y]=[*[v.buffer_address() for v in tensors],e]
        accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_batch_actuation_reader.cpp'),core_ranges=cores,compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb=tt.CBDescriptor(total_size=16384,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
        return tt.slice(self.force,[0,0],[self.b,36],[1,1]),tt.slice(self.generalized,[0,0],[self.b,54],[1,1])
