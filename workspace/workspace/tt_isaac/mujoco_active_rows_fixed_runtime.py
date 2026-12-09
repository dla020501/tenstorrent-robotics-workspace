"""Persistent public packing/force slots allocated before any Newton trace."""
from .mujoco_active_rows_runtime import DeviceActiveRows


class FixedDeviceActiveRows(DeviceActiveRows):
    def __init__(self,device,utils):
        super().__init__(device,utils)
        import torch
        tt=self.tt
        self.public_pack=[tt.from_torch(torch.zeros(shape),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
            for shape in ((64,5),(228,54),(228,),(228,))]
        self.public_force=tt.from_torch(torch.zeros((37521,)),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
        self.public_flag=tt.from_torch(torch.zeros((),dtype=torch.uint32),dtype=tt.uint32,layout=tt.ROW_MAJOR_LAYOUT,device=device)

    def pack(self,*inputs):
        values=super().pack(*inputs)
        for value,target in zip(values,self.public_pack,strict=True):self.tt.copy(self.tt.to_layout(value,target.layout),target)
        return self.public_pack

    def expand(self,force):
        value=super().expand(force);self.tt.copy(self.tt.to_layout(value,self.public_force.layout),self.public_force)
        return self.public_force

    def fallback_flag(self):
        value=super().fallback_flag();self.tt.copy(value,self.public_flag)
        return self.public_flag
