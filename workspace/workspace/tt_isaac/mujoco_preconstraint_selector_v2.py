"""Preserve selector INT32 graph inputs, expose a UINT32 dispatcher flag."""
from .mujoco_preconstraint_selector import DeviceContactSelector as OriginalSelector


class DeviceContactSelector(OriginalSelector):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        import torch
        self.control_flag=self.tt.from_torch(torch.zeros((),dtype=torch.uint32),dtype=self.tt.uint32,
            layout=self.tt.ROW_MAJOR_LAYOUT,device=self.device)

    def select(self,dist):
        mapping,count,flag=super().select(dist)
        self.tt.copy(self.tt.typecast(flag,self.tt.uint32),self.control_flag)
        return mapping,count,self.control_flag
