"""Fifty-six original contact providers with parallel original-slot assembly."""
import numpy as np
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch_collision_parallel_v3 import BatchCollision as PreviousCollision
from .mujoco_batch_cad_runtime import DeviceBatchCADContacts


class BatchCollision(PreviousCollision):
    def __init__(self,device,utils,batch_size):
        folder=DATA/'decplm/mujoco-adaptive/batch16-extra-contacts-v1';proof=read_json(folder/'audit.json')
        assert proof['passed'] and proof['independent_original_c_verified'] and closed(proof['sources_sha256'])
        assert proof['groups']==['g44','g47','g49','g50','g58'] and proof['batch_sizes']==[4,16]
        super().__init__(device,utils,batch_size)
        with np.load(folder.parent/'cplanemesh-v1/geometry.npz') as z:vertices=z['vertices'].copy()
        shared=next(iter(self.providers.values())).vertices
        for spec in read_json(folder/'reference.json')['groups']:
            g=spec['group'];schema=next(v for v in self.groups if v['id']==g)
            assert g not in self.providers and schema['pair_count']==spec['pairs'] and schema['slots_per_pair']==spec['slots'] and spec['family']=='convex'
            with np.load(folder/(g+'-metadata.npz')) as z:meta=z['packed'].copy()
            self.providers[g]=DeviceBatchCADContacts(device,utils,meta,vertices,spec['slots'],'convex',batch_size,shared);self.modes[g]=2;self.capacities[g]=1
        assert len(self.providers)==56
