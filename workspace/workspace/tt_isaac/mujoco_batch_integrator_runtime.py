"""Persistent per-environment FP64 state and original position integration on RISC."""
import numpy as np
from .storage import ROOT


class DeviceBatchIntegrator:
    def __init__(self,device,utils,joints,initial):
        import torch,ttnn
        self.tt,self.torch,self.device,self.utils=ttnn,torch,device,utils
        if joints.dtype!=np.int32 or joints.shape!=(39,3):raise ValueError('Original 39 joint metadata rows required')
        initial=np.asarray(initial)
        if initial.ndim!=2 or initial.shape[1]!=112:raise ValueError('Complete batched initial state required')
        b=self.batch_size=initial.shape[0];grid=device.compute_with_storage_grid_size()
        if not 1<=b<=grid.x*grid.y:raise ValueError('One available device core per environment required')
        self.cores=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(b)]
        metadata=np.zeros((1,128),dtype='int32');metadata[0,:117]=joints.ravel()
        self.joints=self.upload(metadata,ttnn.int32);self.state=self.upload_state(initial)
        self.outputs=[self.upload(np.zeros((b,w),dtype='float32'),ttnn.float32) for w in (64,64,8)]

    def upload(self,value,dtype):
        return self.tt.from_torch(self.torch.from_numpy(value.copy()),dtype=dtype,layout=self.tt.ROW_MAJOR_LAYOUT,device=self.device)

    def upload_state(self,initial):
        initial=np.asarray(initial)
        if initial.shape!=(self.batch_size,112) or initial.dtype!=np.float64 or not np.isfinite(initial).all():raise ValueError('Finite complete FP64 reset states required')
        return self.upload(initial.view('uint32'),self.tt.uint32)

    def launch(self,tensors,kernel,extra,size):
        tt=self.tt;cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in self.cores]);args=tt.RuntimeArgs()
        for env,c in enumerate(self.cores):args[c.x][c.y]=[*[t.buffer_address() for t in tensors],*extra(env)]
        accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        k=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels'/kernel),core_ranges=cores,compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb=tt.CBDescriptor(total_size=size,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[k],cbs=[cb],semaphores=[]))

    def reset(self,initial,mask=None):
        if mask is None:mask=[1]*self.batch_size
        if len(mask)!=self.batch_size or any(v not in (0,1,False,True) for v in mask):raise ValueError('One binary reset flag per environment required')
        value=self.upload_state(initial)
        self.launch([value,self.state],'mujoco_batch_state_reset_reader.cpp',lambda e:[e,int(mask[e])],4096)

    def __call__(self,acceleration):
        tt=self.tt;b=self.batch_size
        if tuple(acceleration.shape)!=(b,54) or acceleration.dtype!=tt.float32:raise ValueError('Complete batched implicit accelerations required')
        acceleration=tt.pad(tt.to_layout(acceleration,tt.ROW_MAJOR_LAYOUT),[(0,0),(0,10)],0.)
        self.launch([acceleration,self.state,self.joints,*self.outputs],'mujoco_batch_integrator_reader.cpp',lambda e:[39,e],8192)
        return [tt.reshape(tt.slice(self.outputs[2],[0,0],[b,1],[1,1]),(b,)),tt.slice(self.outputs[0],[0,0],[b,57],[1,1]),tt.slice(self.outputs[1],[0,0],[b,54],[1,1])]
