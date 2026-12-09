"""Persistent selected friction and original-address force restoration on device."""
from .mujoco_active_rows_fixed_runtime import FixedDeviceActiveRows


class SelectedContactMaterial(FixedDeviceActiveRows):
    def __init__(self,device,utils,selector,friction):
        super().__init__(device,utils)
        tt=self.tt
        if tuple(friction.shape)!=(12495,5) or friction.dtype!=tt.float32:raise ValueError('Original full friction table required')
        self.indices,self.status=selector.indices,selector.status
        self.original_friction=tt.pad(tt.to_layout(friction,tt.ROW_MAJOR_LAYOUT),[(0,0),(0,3)],0.)
        self.friction=self.public_pack[0]

    def gather(self):
        tt=self.tt
        self.launch('mujoco_preconstraint_material_reader.cpp',[self.original_friction,self.indices,self.status,self.outputs[3]])
        value=tt.slice(self.outputs[3],[0,0],[64,5],[1,1])
        tt.copy(tt.to_layout(value,self.friction.layout),self.friction)
        return self.friction
