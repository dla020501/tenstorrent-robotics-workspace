"""Original implicit-fast effective-mass solve on one device core per environment."""
import numpy as np
from .storage import ROOT


class DeviceBatchImplicit:
    def __init__(self,device,utils,metadata,batch_size):
        import torch,ttnn
        self.tt,self.device,self.utils=ttnn,device,utils
        grid=device.compute_with_storage_grid_size();b=self.b=batch_size
        if not 1<=b<=grid.x*grid.y:raise ValueError('One device core per environment required')
        if metadata.shape!=(128,) or metadata.dtype!=np.float64 or not np.isfinite(metadata).all():raise ValueError('Original finite implicit metadata required')
        def upload(v,dtype):return ttnn.from_torch(torch.from_numpy(v.copy()),dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        self.metadata=upload(metadata.view('uint32').reshape(1,256),ttnn.uint32)
        self.output=upload(np.zeros((b,64),dtype='float32'),ttnn.float32)
        self.raw=upload(np.zeros((b,128),dtype='uint32'),ttnn.uint32)
        self.status=upload(np.zeros((b,8),dtype='uint32'),ttnn.uint32)
        self.cores=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(b)]

    def __call__(self,mass,moment,smooth,constraint):
        tt=self.tt;b=self.b;values=[]
        for tensor,shape in zip((mass,moment,smooth,constraint),((b,54,54),(b,36,54),(b,54),(b,54)),strict=True):
            if tuple(tensor.shape)!=shape or tensor.dtype!=tt.float32:raise ValueError('Complete original batch implicit inputs required')
            tensor=tt.reshape(tt.to_layout(tensor,tt.ROW_MAJOR_LAYOUT),(-1,54));values.append(tt.pad(tensor,[(0,0),(0,10)],0.))
        tensors=[*values,self.metadata,self.output,self.raw,self.status]
        cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in self.cores]);args=tt.RuntimeArgs()
        for env,c in enumerate(self.cores):args[c.x][c.y]=[*[t.buffer_address() for t in tensors],env]
        accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_implicit_sparse_assembly_reader_v1.cpp'),core_ranges=cores,compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb=tt.CBDescriptor(total_size=65536,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
        flags=self.utils.get_control_flags(tt.reshape(tt.slice(self.status,[0,0],[b,1],[1,1]),(b,)))
        if any(flags):raise ValueError('Invalid batch implicit system: '+str(flags))
        return tt.slice(self.output,[0,0],[b,54],[1,1])
