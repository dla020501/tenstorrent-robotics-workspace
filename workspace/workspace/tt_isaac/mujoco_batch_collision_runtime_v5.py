"""Add independently validated g93 for controlled/reset trajectories."""
import numpy as np
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch_collision_runtime_v4 import BatchCollision as PreviousCollision
from .mujoco_batch_cad_runtime import DeviceBatchCADContacts

class BatchCollision(PreviousCollision):
    def __init__(self,device,utils,batch_size):
        folder=DATA/'decplm/mujoco-adaptive/batch16-control-extra-v1';proof=read_json(folder/'audit.json')
        assert proof['passed'] and proof['independent_original_c_verified'] and closed(proof['sources_sha256']) and proof['groups']==['g93'] and proof['batch_sizes']==[4,16]
        super().__init__(device,utils,batch_size)
        with np.load(folder.parent/'cplanemesh-v1/geometry.npz') as z:vertices=z['vertices'].copy()
        spec=read_json(folder/'reference.json')['groups'][0];schema=next(g for g in self.groups if g['id']=='g93');assert spec['group']=='g93' and schema['pair_count']==spec['pairs'] and schema['slots_per_pair']==spec['slots'] and 'g93' not in self.providers
        with np.load(folder/'g93-metadata.npz') as z:metadata=z['packed'].copy()
        shared=next(iter(self.providers.values())).vertices;self.providers['g93']=DeviceBatchCADContacts(device,utils,metadata,vertices,spec['slots'],'convex',batch_size,shared);self.modes['g93']=2;self.capacities['g93']=1;assert len(self.providers)==57
