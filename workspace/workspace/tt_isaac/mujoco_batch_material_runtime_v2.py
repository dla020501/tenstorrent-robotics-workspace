"""Parallel selected friction and original-address force restoration."""
import numpy as np
from .mujoco_batch_contacts_runtime import DeviceBatchContacts


class DeviceBatchMaterial:
    launch=DeviceBatchContacts.launch
    def __init__(self,device,utils,contacts,friction):
        import torch,ttnn
        self.tt=self.ttnn=ttnn;self.device=device;self.batch_size=b=contacts.batch_size;self.core_coords=contacts.core_coords
        self.mapping,self.selection_status=contacts.mapping,contacts.status
        f=np.asarray(friction,np.float32)
        if f.shape!=(12495,5) or not np.isfinite(f).all():raise ValueError('Original complete finite friction metadata required')
        def upload(x,dtype=ttnn.float32):return ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(x)),dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        self.original_friction=upload(np.pad(f,((0,0),(0,3))))
        self.raw_friction=upload(np.zeros((b*64,8),np.float32));self.friction=upload(np.zeros((b,64,5),np.float32))
        self.raw_force=upload(np.zeros((b*147,256),np.float32));self.force=upload(np.zeros((b,37521),np.float32))
        self.status=upload(np.zeros((b,8),np.uint32),ttnn.uint32)
    def gather(self):
        tt=self.tt;b=self.batch_size
        self.launch('mujoco_batch_material_reader_v2.cpp',[self.original_friction,self.mapping,self.selection_status,self.raw_friction,self.status])
        tt.copy(tt.reshape(tt.slice(self.raw_friction,[0,0],[b*64,5],[1,1]),(b,64,5)),self.friction)
        return self.friction
    def expand(self,force):
        tt=self.tt;b=self.batch_size
        if tuple(force.shape)!=(b,228) or force.dtype!=tt.float32:raise ValueError('Complete batched compact force required')
        force=tt.pad(tt.to_layout(force,tt.ROW_MAJOR_LAYOUT),[(0,0),(0,28)],0.)
        self.launch('mujoco_batch_force_expand_reader_v2.cpp',[force,self.mapping,self.selection_status,self.raw_force,self.status])
        tt.copy(tt.slice(tt.reshape(self.raw_force,(b,37632)),[0,0],[b,37521],[1,1]),self.force)
        return self.force
