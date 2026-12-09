"""Device-only full implicit-fast solve with persistent outputs."""
import numpy as np
from .storage import ROOT


class DeviceImplicit:
    def __init__(self,device,utils,metadata):
        import torch,ttnn
        if metadata.shape!=(128,) or metadata.dtype!=np.float64:
            raise ValueError('Original affine velocity bias and damping metadata required')
        self.device,self.tt,self.torch=device,ttnn,torch
        self.metadata=ttnn.from_torch(torch.from_numpy(metadata.copy().view('uint32').reshape(1,256)),
            dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        self.output=ttnn.from_torch(torch.zeros((1,64)),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        self.raw=ttnn.from_torch(torch.zeros((1,128),dtype=torch.uint32),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)

    def __call__(self,mass,moment,smooth,constraint):
        tt=self.tt;values=[]
        for tensor,shape in zip((mass,moment,smooth,constraint),((54,54),(36,54),(54,),(54,)),strict=True):
            if tuple(tensor.shape)!=shape or tensor.dtype!=tt.float32:raise ValueError('Complete original implicit inputs required')
            tensor=tt.to_layout(tensor,tt.ROW_MAJOR_LAYOUT)
            tensor=tt.reshape(tensor,(shape[0],54) if len(shape)==2 else (1,54))
            values.append(tt.pad(tensor,[(0,0),(0,10)],0.))
        tensors=[*values,self.metadata,self.output,self.raw]
        core=tt.CoreCoord(0,0);cores=tt.CoreRangeSet([tt.CoreRange(core,core)])
        args=tt.RuntimeArgs();args[0][0]=[t.buffer_address() for t in tensors]
        accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_precision_implicit_reader.cpp'),
            core_ranges=cores,compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,
            runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb=tt.CBDescriptor(total_size=65536,core_ranges=cores,
            format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
        return [tt.reshape(tt.slice(self.output,[0,0],[1,54],[1,1]),(54,))]
