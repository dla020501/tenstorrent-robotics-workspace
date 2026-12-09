"""Device-selected dynamic geometry and material inputs for original constraints."""
import numpy as np
from .storage import ROOT


class DeviceSelectedContactInputs:
    def __init__(self,device,utils,metadata):
        import torch,ttnn
        self.tt=self.ttnn=ttnn;self.device,self.utils=device,utils
        def upload(value,dtype):
            return ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(value)),dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        fields=[np.asarray(metadata[k],np.float32).reshape(12495,-1) for k in ('includemargin','friction','solref','solreffriction','solimp')]
        real=np.concatenate(fields,axis=1);geom=np.asarray(metadata['geom'],np.int32)
        if real.shape!=(12495,15) or geom.shape!=(12495,2) or not np.isfinite(real).all() or (geom<0).any() or (geom>=118).any():raise ValueError('Complete finite original contact metadata required')
        words=np.zeros((12495,32),np.uint32);words[:,:15]=np.ascontiguousarray(real).view(np.uint32);words[:,15:17]=np.ascontiguousarray(geom).view(np.uint32)
        self.metadata=upload(words,ttnn.uint32)
        self.raw=[upload(np.zeros(shape,np.float32),ttnn.float32) for shape in ((64,8),(64,8),(64,16),(64,16))]
        self.geom=upload(np.zeros((64,8),np.int32),ttnn.int32);self.status=upload(np.zeros((1,8),np.uint32),ttnn.uint32)
        shapes=((64,),(64,3),(64,3,3),(64,),(64,5),(64,2),(64,2),(64,5),(64,2))
        self.outputs=[upload(np.zeros(shape,np.int32 if i==8 else np.float32),ttnn.int32 if i==8 else ttnn.float32) for i,shape in enumerate(shapes)]

    def __call__(self,dist,pos,frame,mapping,status):
        tt=self.tt
        for value,shape in ((dist,(12495,)),(pos,(12495,3)),(frame,(12495,3,3))):
            if tuple(value.shape)!=shape or value.dtype!=tt.float32:raise ValueError('All original FP32 contact geometry required')
        if tuple(mapping.shape)!=(1,64) or tuple(status.shape)!=(1,8) or mapping.dtype not in (tt.int32,tt.uint32) or status.dtype not in (tt.int32,tt.uint32):raise ValueError('Complete integer device selector output required')
        dist=tt.reshape(tt.pad(tt.reshape(tt.to_layout(dist,tt.ROW_MAJOR_LAYOUT),(1,12495)),[(0,0),(0,49)],0.),(49,256))
        pos=tt.pad(tt.to_layout(pos,tt.ROW_MAJOR_LAYOUT),[(0,0),(0,5)],0.)
        frame=tt.pad(tt.reshape(tt.to_layout(frame,tt.ROW_MAJOR_LAYOUT),(12495,9)),[(0,0),(0,7)],0.)
        tensors=[dist,pos,frame,self.metadata,mapping,status,*self.raw,self.geom,self.status]
        core=tt.CoreCoord(0,0);cores=tt.CoreRangeSet([tt.CoreRange(core,core)])
        args=tt.RuntimeArgs();args[0][0]=[v.buffer_address() for v in tensors]
        accessors=[x for t in tensors for x in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_preconstraint_gather_reader_v2.cpp'),core_ranges=cores,
            compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb=tt.CBDescriptor(total_size=16384,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
        slices=[(self.raw[0],0,1),(self.raw[1],0,3),(self.raw[2],0,9),(self.raw[3],0,1),(self.raw[3],1,6),(self.raw[3],6,8),(self.raw[3],8,10),(self.raw[3],10,15),(self.geom,0,2)]
        for target,(source,start,end) in zip(self.outputs,slices,strict=True):
            value=tt.reshape(tt.slice(source,[0,start],[64,end],[1,1]),target.shape)
            tt.copy(value,target)
        return self.outputs
