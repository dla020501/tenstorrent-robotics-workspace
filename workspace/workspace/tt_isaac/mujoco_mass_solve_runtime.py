"""One device RISC FP64 triangular solve with a persistent FP32 direction slot.

Software FP64 on a device RISC core, not Tensix FP64 tensor hardware.
"""
from .storage import ROOT


class DeviceMassSolve:
    def __init__(self,device,utils):
        import torch,ttnn
        self.tt,self.device,self.utils=ttnn,device,utils
        def zeros(shape,dtype=ttnn.float32):
            return ttnn.from_torch(torch.zeros(shape,dtype=torch.uint32 if dtype==ttnn.uint32 else torch.float32),dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        self.output=zeros((1,64));self.raw=zeros((1,128),ttnn.uint32);self.direction=zeros((54,))

    def __call__(self,matrix,gradient):
        tt=self.tt;inputs=[]
        for value,shape in ((matrix,(54,54)),(gradient,(54,))):
            if tuple(value.shape)!=shape or value.dtype!=tt.float32:raise ValueError('Full FP32 upper Cholesky factor and force required')
            value=tt.reshape(tt.to_layout(value,tt.ROW_MAJOR_LAYOUT),(54,54) if len(shape)==2 else (1,54))
            inputs.append(tt.pad(value,[(0,0),(0,10)],0.))
        tensors=[*inputs,self.output,self.raw]
        core=tt.CoreCoord(0,0);cores=tt.CoreRangeSet([tt.CoreRange(core,core)])
        args=tt.RuntimeArgs();args[0][0]=[t.buffer_address() for t in tensors]
        accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_mass_solve_reader.cpp'),
            core_ranges=cores,compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb=tt.CBDescriptor(total_size=65536,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
        value=tt.reshape(tt.slice(self.output,[0,0],[1,54],[1,1]),(54,))
        tt.copy(value,self.direction)
        return self.direction
