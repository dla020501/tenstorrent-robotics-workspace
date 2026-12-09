"""Nominal unit-gear hinge actuation using private FP64 joint position and velocity."""
import numpy as np
from .storage import ROOT

class DevicePrivateActuation:
    def __init__(self,device,utils,private,real,flags,mapping):
        import torch,ttnn as tt
        self.tt,self.device,self.private=tt,device,private;self.b=b=int(private.shape[0])
        assert tuple(private.shape)==(b,224) and private.dtype==tt.uint32
        assert real.shape==(512,) and real.dtype==np.float64 and flags.shape==(128,) and flags.dtype==np.int32 and mapping.shape==(128,) and mapping.dtype==np.int32
        assert len(set(mapping[64:100].tolist()))==36 and np.all((mapping[:36]>=0)&(mapping[:36]<57)) and np.all((mapping[64:100]>=0)&(mapping[64:100]<54))
        def upload(x,dtype):return tt.from_torch(torch.from_numpy(x.copy()),dtype=dtype,layout=tt.ROW_MAJOR_LAYOUT,device=device)
        self.real=upload(real.view('uint32').reshape(1,1024),tt.uint32);self.flags=upload(flags.reshape(1,128),tt.int32);self.mapping=upload(mapping.reshape(1,128),tt.int32)
        self.force=upload(np.zeros((b,64),np.float32),tt.float32);self.generalized=upload(np.zeros((b,64),np.float32),tt.float32)
        grid=device.compute_with_storage_grid_size();assert 1<=b<=grid.x*grid.y;self.cores=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(b)]
    def __call__(self,ctrl,*diagnostic_transmission):
        tt=self.tt;b=self.b
        if tuple(ctrl.shape)!=(b,36) or ctrl.dtype!=tt.float32:raise ValueError('Complete batch control required')
        ctrl=tt.pad(tt.to_layout(ctrl,tt.ROW_MAJOR_LAYOUT),[(0,0),(0,28)],0.)
        tensors=[ctrl,self.private,self.real,self.flags,self.mapping,self.force,self.generalized];cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in self.cores]);args=tt.RuntimeArgs()
        for env,c in enumerate(self.cores):args[c.x][c.y]=[*[v.buffer_address() for v in tensors],env]
        accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_private_actuation_reader.cpp'),core_ranges=cores,compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb=tt.CBDescriptor(total_size=8192,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
        return tt.slice(self.force,[0,0],[b,36],[1,1]),tt.slice(self.generalized,[0,0],[b,54],[1,1])
