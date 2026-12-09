"""Parallel per-environment contact selection and gather on device RISC cores.

Nominal original model metadata is shared; all dynamic geometry, mappings,
counts, and fallback flags remain separate for each environment.
"""
import numpy as np
from .storage import ROOT
from .mujoco_preconstraint_gather_runtime_v2 import DeviceSelectedContactInputs


class DeviceBatchContacts:
    def __init__(self,device,utils,metadata,batch_size):
        import torch,ttnn
        self.tt=self.ttnn=ttnn;self.device=device;self.batch_size=batch_size
        grid=device.compute_with_storage_grid_size()
        if not isinstance(batch_size,int) or batch_size<1 or batch_size>grid.x*grid.y:raise ValueError('One available device core per environment required')
        self.core_coords=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(batch_size)]
        if np.any(np.asarray(metadata['includemargin'])!=0):raise ValueError('Original exact zero margins required')
        # Reuse the independently verified static metadata encoding.
        metadata_builder=DeviceSelectedContactInputs(device,utils,metadata);self.metadata=metadata_builder.metadata
        def zeros(shape,dtype=ttnn.float32):
            a=torch.zeros(shape,dtype=torch.int32 if dtype==ttnn.int32 else torch.uint32 if dtype==ttnn.uint32 else torch.float32)
            return ttnn.from_torch(a,dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        b=batch_size
        self.mapping=zeros((b,64),ttnn.int32);self.selection_status=zeros((b,8),ttnn.uint32)
        self.status=zeros((b,8),ttnn.uint32);self.count=zeros((b,),ttnn.int32)
        self.raw=[zeros((b*64,n)) for n in (8,8,16,16)];self.geom=zeros((b*64,8),ttnn.int32)
        shapes=((b,64),(b,64,3),(b,64,3,3),(b,64),(b,64,5),(b,64,2),(b,64,2),(b,64,5),(b,64,2))
        self.outputs=[zeros(shape,ttnn.int32 if i==8 else ttnn.float32) for i,shape in enumerate(shapes)]

    def launch(self,name,tensors):
        tt=self.tt;cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in self.core_coords]);args=tt.RuntimeArgs()
        for env,c in enumerate(self.core_coords):args[c.x][c.y]=[*[t.buffer_address() for t in tensors],env]
        accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels'/name),core_ranges=cores,compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb=tt.CBDescriptor(total_size=16384,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))

    def __call__(self,dist,pos,frame):
        tt=self.tt;b=self.batch_size
        for value,shape in ((dist,(b,12495)),(pos,(b,12495,3)),(frame,(b,12495,3,3))):
            if tuple(value.shape)!=shape or value.dtype!=tt.float32:raise ValueError('Complete per-environment FP32 contact geometry required')
        dist=tt.reshape(tt.pad(tt.to_layout(dist,tt.ROW_MAJOR_LAYOUT),[(0,0),(0,49)],0.),(b*49,256))
        pos=tt.pad(tt.reshape(tt.to_layout(pos,tt.ROW_MAJOR_LAYOUT),(b*12495,3)),[(0,0),(0,5)],0.)
        frame=tt.pad(tt.reshape(tt.to_layout(frame,tt.ROW_MAJOR_LAYOUT),(b*12495,9)),[(0,0),(0,7)],0.)
        self.launch('mujoco_batch_contact_select_reader.cpp',[dist,self.mapping,self.selection_status])
        self.launch('mujoco_batch_contact_gather_reader.cpp',[dist,pos,frame,self.metadata,self.mapping,self.selection_status,*self.raw,self.geom,self.status])
        slices=[(self.raw[0],0,1),(self.raw[1],0,3),(self.raw[2],0,9),(self.raw[3],0,1),(self.raw[3],1,6),(self.raw[3],6,8),(self.raw[3],8,10),(self.raw[3],10,15),(self.geom,0,2)]
        for target,(source,start,end) in zip(self.outputs,slices,strict=True):tt.copy(tt.reshape(tt.slice(source,[0,start],[b*64,end],[1,1]),target.shape),target)
        tt.copy(tt.reshape(tt.typecast(tt.slice(self.selection_status,[0,1],[b,2],[1,1]),tt.int32),(b,)),self.count)
        return self.outputs
