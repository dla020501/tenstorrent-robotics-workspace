"""Complete AABB/plane broadphase on a device RISC core, with persistent outputs."""
import numpy as np
from .storage import ROOT


class DeviceBroadphase:
    def __init__(self,device,utils,metadata):
        import torch,ttnn
        self.tt=self.ttnn=ttnn;self.device,self.utils=device,utils
        def upload(value):
            return ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(value,dtype=np.uint32)),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        bounds=np.ascontiguousarray(metadata['bounds'],dtype=np.float64)
        plane=np.ascontiguousarray(metadata['plane'],dtype=np.uint32)
        pairs=np.ascontiguousarray(metadata['pairs'],dtype=np.uint32)
        groups=np.ascontiguousarray(metadata['pair_groups'],dtype=np.uint32)
        margin=np.array([metadata['margin']],dtype=np.float64)
        if bounds.shape!=(118,6) or plane.shape!=(118,) or pairs.shape!=(2402,2) or groups.shape!=(2402,):raise ValueError('Full original broadphase metadata required')
        if not np.isfinite(bounds).all() or not np.isfinite(margin).all() or (bounds[:,3:]<0).any() or margin[0]<0 or pairs.max()>=118 or groups.max()>=185:raise ValueError('Invalid broadphase metadata')
        words=np.concatenate([bounds.view(np.uint32).ravel(),plane,pairs.ravel(),groups,margin.view(np.uint32)])
        if words.size!=8742:raise ValueError('Unexpected metadata packing')
        self.metadata=upload(np.pad(words,(0,8960-words.size)).reshape(35,256))
        self.raw_pairs=upload(np.zeros((10,256),np.uint32));self.raw_groups=upload(np.zeros((1,192),np.uint32))
        self.status=upload(np.zeros((1,8),np.uint32))
        self.pairs=upload(np.zeros(2402,np.uint32));self.groups=upload(np.zeros(185,np.uint32))

    def __call__(self,position,rotation):
        tt=self.tt;inputs=[]
        for value,shape,size in ((position,(118,3),384),(rotation,(118,3,3),1152)):
            if tuple(value.shape)!=shape or value.dtype!=tt.float32:raise ValueError('Complete FP32 geometry required')
            count=int(np.prod(shape))
            value=tt.reshape(tt.to_layout(value,tt.ROW_MAJOR_LAYOUT),(1,count))
            inputs.append(tt.reshape(tt.pad(value,[(0,0),(0,size-count)],0.),(size//128,128)))
        tensors=[self.metadata,*inputs,self.raw_pairs,self.raw_groups,self.status]
        core=tt.CoreCoord(0,0);cores=tt.CoreRangeSet([tt.CoreRange(core,core)])
        args=tt.RuntimeArgs();args[0][0]=[t.buffer_address() for t in tensors]
        accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_broadphase_fused_reader.cpp'),
            core_ranges=cores,compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb=tt.CBDescriptor(total_size=65536,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
        for raw,target,count,size in ((self.raw_pairs,self.pairs,2402,2560),(self.raw_groups,self.groups,185,192)):
            value=tt.reshape(tt.slice(tt.reshape(raw,(1,size)),[0,0],[1,count],[1,1]),(count,))
            tt.copy(value,target)
        return self.pairs,self.groups
