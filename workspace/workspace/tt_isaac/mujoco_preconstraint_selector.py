"""Exact zero-margin device selector with persistent public trace inputs."""
import numpy as np
from .mujoco_active_rows_runtime import DeviceActiveRows


class DeviceContactSelector:
    launch = DeviceActiveRows.launch

    def __init__(self,device,utils,margin):
        import torch,ttnn
        margin=np.asarray(margin)
        if margin.shape!=(12495,) or not np.isfinite(margin).all() or np.any(margin!=0):
            raise ValueError('This selector requires all original 12495 margins exactly zero')
        self.tt,self.ttnn,self.device,self.utils=ttnn,ttnn,device,utils
        def zeros(shape):
            return ttnn.from_torch(torch.zeros(shape,dtype=torch.int32),dtype=ttnn.int32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        self.indices=zeros((1,64));self.status=zeros((1,8))
        self.mapping=zeros((64,));self.count=zeros(());self.flag=zeros(())

    def select(self,dist):
        tt=self.tt
        if tuple(dist.shape)!=(12495,) or dist.dtype!=tt.float32:raise ValueError('All original float32 distances required')
        value=tt.reshape(tt.to_layout(dist,tt.ROW_MAJOR_LAYOUT),(1,12495))
        value=tt.reshape(tt.pad(value,[(0,0),(0,49)],0.),(49,256))
        self.launch('mujoco_preconstraint_select_reader.cpp',[value,self.indices,self.status])
        from .decplm_world import Program
        Program.copy_into(self,tt.reshape(self.indices,(64,)),self.mapping)
        Program.copy_into(self,tt.reshape(tt.slice(self.status,[0,1],[1,2],[1,1]),()),self.count)
        Program.copy_into(self,tt.reshape(tt.slice(self.status,[0,0],[1,1],[1,1]),()),self.flag)
        return self.mapping,self.count,self.flag
