"""Device-only exact bit-preserving contact packing and force scattering."""
from .storage import ROOT


class DeviceActiveRows:
    def __init__(self,device,utils):
        import torch,ttnn
        self.tt,self.device=ttnn,device
        def zeros(shape,dtype=ttnn.float32):
            value=torch.zeros(shape,dtype=torch.int32 if dtype==ttnn.int32 else torch.uint32 if dtype==ttnn.uint32 else torch.float32)
            return ttnn.from_torch(value,dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        self.outputs=[zeros((228,64)),zeros((1,256)),zeros((1,256)),zeros((64,8))]
        self.indices=zeros((1,64),ttnn.int32);self.status=zeros((1,8),ttnn.uint32)
        self.full_force=zeros((147,256))

    def launch(self,name,tensors):
        tt=self.tt;core=tt.CoreCoord(0,0);cores=tt.CoreRangeSet([tt.CoreRange(core,core)])
        args=tt.RuntimeArgs();args[0][0]=[t.buffer_address() for t in tensors]
        accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels'/name),core_ranges=cores,
            compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb=tt.CBDescriptor(total_size=16384,core_ranges=cores,
            format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))

    def pack(self,jac,weight,target,friction):
        tt=self.tt
        for x,shape in zip((jac,weight,target,friction),((37521,54),(37521,),(37521,),(12495,5)),strict=True):
            if tuple(x.shape)!=shape or x.dtype!=tt.float32:raise ValueError('Complete original contact/limit arrays required')
        jac=tt.pad(tt.to_layout(jac,tt.ROW_MAJOR_LAYOUT),[(0,0),(0,10)],0.)
        def vector(x):
            x=tt.reshape(tt.to_layout(x,tt.ROW_MAJOR_LAYOUT),(1,37521))
            return tt.reshape(tt.pad(x,[(0,0),(0,111)],0.),(147,256))
        weight,target=vector(weight),vector(target)
        friction=tt.pad(tt.to_layout(friction,tt.ROW_MAJOR_LAYOUT),[(0,0),(0,3)],0.)
        self.launch('mujoco_active_rows_pack_reader.cpp',[jac,weight,target,friction,*self.outputs,self.indices,self.status])
        pj,pd,pt,pf=self.outputs
        return [tt.slice(pf,[0,0],[64,5],[1,1]),tt.slice(pj,[0,0],[228,54],[1,1]),
            tt.reshape(tt.slice(pd,[0,0],[1,228],[1,1]),(228,)),tt.reshape(tt.slice(pt,[0,0],[1,228],[1,1]),(228,))]

    def fallback_flag(self):
        tt=self.tt
        return tt.reshape(tt.slice(self.status,[0,0],[1,1],[1,1]),())

    def expand(self,force):
        tt=self.tt
        if tuple(force.shape)!=(228,) or force.dtype!=tt.float32:raise ValueError('All compact force rows required')
        force=tt.pad(tt.reshape(tt.to_layout(force,tt.ROW_MAJOR_LAYOUT),(1,228)),[(0,0),(0,28)],0.)
        self.launch('mujoco_active_rows_expand_reader.cpp',[force,self.indices,self.status,self.full_force])
        return tt.reshape(tt.slice(tt.reshape(self.full_force,(1,37632)),[0,0],[1,37521],[1,1]),(37521,))
