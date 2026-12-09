"""Complete AABB/plane broadphase on a device RISC core, with persistent outputs."""
import numpy as np
from .storage import ROOT


class DeviceBatchBroadphase:
    def __init__(self,device,utils,metadata,batch_size):
        import torch,ttnn
        self.tt=self.ttnn=ttnn;self.device,self.utils=device,utils
        b=self.batch_size=batch_size;grid=device.compute_with_storage_grid_size()
        if not isinstance(b,int) or not 1<=b<=grid.x*grid.y:raise ValueError("One available device core per environment required")
        self.cores=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(b)]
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
        self.raw_pairs=upload(np.zeros((b*10,256),np.uint32));self.raw_groups=upload(np.zeros((b,192),np.uint32))
        self.status=upload(np.zeros((b,8),np.uint32))
        self.pairs=upload(np.zeros((b,2402),np.uint32));self.groups=upload(np.zeros((b,185),np.uint32))

    def __call__(self,position,rotation):
        tt=self.tt;b=self.batch_size;inputs=[]
        for value,shape,size in ((position,(118,3),384),(rotation,(118,3,3),1152)):
            if tuple(value.shape)!=(b,*shape) or value.dtype!=tt.float32:raise ValueError('Complete batched FP32 geometry required')
            count=int(np.prod(shape))
            value=tt.reshape(tt.to_layout(value,tt.ROW_MAJOR_LAYOUT),(b,count))
            inputs.append(tt.reshape(tt.pad(value,[(0,0),(0,size-count)],0.),(b*size//128,128)))
        tensors=[self.metadata,*inputs,self.raw_pairs,self.raw_groups,self.status]
        cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in self.cores]);args=tt.RuntimeArgs()
        for env,c in enumerate(self.cores):args[c.x][c.y]=[*[t.buffer_address() for t in tensors],env]
        accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_batch_broadphase_reader.cpp'),
            core_ranges=cores,compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb=tt.CBDescriptor(total_size=65536,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
        for raw,target,count,size in ((self.raw_pairs,self.pairs,2402,2560),(self.raw_groups,self.groups,185,192)):
            value=tt.slice(tt.reshape(raw,(b,size)),[0,0],[b,count],[1,1]);tt.copy(value,target)
        return self.pairs,self.groups
