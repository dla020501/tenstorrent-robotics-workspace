"""One device RISC FP64 Cholesky solve with a persistent FP32 direction slot.

Software FP64 on a device RISC core, not Tensix FP64 tensor hardware.
"""
from .storage import ROOT


class DeviceMixedNewtonDirection:
    def __init__(self,device,utils,batch_size,lanes=4):
        import torch,ttnn
        self.tt,self.device,self.utils=ttnn,device,utils
        self.batch_size=batch_size;self.lanes=lanes;grid=device.compute_with_storage_grid_size()
        if not isinstance(batch_size,int) or not 1<=batch_size*lanes<=grid.x*grid.y:raise ValueError("One available device core per environment required")
        self.cores=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(batch_size*lanes)]
        def zeros(shape,dtype=ttnn.float32):
            return ttnn.from_torch(torch.zeros(shape,dtype=torch.uint32 if dtype==ttnn.uint32 else torch.float32),dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        self.output=zeros((batch_size,64));self.raw=zeros((batch_size,128),ttnn.uint32);self.direction=zeros((batch_size,54))

    def __call__(self,matrix,gradient):
        tt=self.tt;b=self.batch_size;inputs=[]
        for value,shape in ((matrix,(b,54,54)),):
            if tuple(value.shape)!=shape or value.dtype!=tt.float32:raise ValueError('Complete batched FP32 Hessians and gradients required')
            value=tt.reshape(tt.to_layout(value,tt.ROW_MAJOR_LAYOUT),(b*54,54) if len(shape)==3 else (b,54))
            inputs.append(tt.pad(value,[(0,0),(0,10)],0.))
        assert tuple(gradient.shape)==(b,128) and gradient.dtype==tt.uint32
        inputs.append(gradient)
        tensors=[*inputs,self.output,self.raw]
        cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in self.cores])
        args=tt.RuntimeArgs()
        for i,c in enumerate(self.cores):
            env,lane=divmod(i,self.lanes);peers=[self.device.worker_core_from_logical_core(v) for v in self.cores[env*self.lanes:(env+1)*self.lanes]]
            args[c.x][c.y]=[*[t.buffer_address() for t in tensors],env,lane,self.lanes,*[v for p in peers for v in (p.x,p.y)]]
        accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_mixed_newton_direction_reader.cpp'),
            core_ranges=cores,compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb=tt.CBDescriptor(total_size=131072,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[tt.SemaphoreDescriptor(id=i,core_ranges=cores,initial_value=0) for i in range(3)]))
        value=tt.slice(self.output,[0,0],[b,54],[1,1])
        tt.copy(value,self.direction)
        return self.direction
