"""Validated 51-provider collision pipeline, including batch-trajectory gaps."""
import numpy as np
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch_collision_runtime_v2 import BatchCollision as PreviousCollision
from .mujoco_batch_cad_runtime import DeviceBatchCADContacts


class BatchCollision(PreviousCollision):
    def __init__(self,device,utils,batch_size):
        folder=DATA/'decplm/mujoco-adaptive/batch-extra-contacts-v1';a=read_json(folder/'audit.json')
        if not a.get('passed') or not a.get('independent_original_c_verified') or not closed(a['sources_sha256']):raise ValueError('Independent current five-provider proof required')
        super().__init__(device,utils,batch_size)
        with np.load(folder.parent/'cplanemesh-v1/geometry.npz') as z:vertices=z['vertices'].copy()
        shared=next(iter(self.providers.values())).vertices
        for spec in read_json(folder/'reference.json')['groups']:
            g=spec['group'];schema=next(v for v in self.groups if v['id']==g)
            if g in self.providers or schema['pair_count']!=spec['pairs'] or schema['slots_per_pair']!=spec['slots']:raise ValueError('Original extra group layout mismatch')
            with np.load(folder/(g+'-metadata.npz')) as z:meta=z['packed'].copy()
            self.providers[g]=DeviceBatchCADContacts(device,utils,meta,vertices,spec['slots'],spec['family'],batch_size,shared);self.modes[g]=2;self.capacities[g]=1
        if len(self.providers)!=51:raise ValueError('Exactly 51 independently validated providers required')
