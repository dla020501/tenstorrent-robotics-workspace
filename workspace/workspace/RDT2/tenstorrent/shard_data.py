"""Seekable robot shards with deterministic, checkpointable sample ordering.

Only raw image/action/metadata preprocessing runs on the host. Tar payloads
stay on disk until requested; sampler state contains no learned tensors.
"""
import hashlib
import io
import json
import random
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image


class RobotShardStream:
    def __init__(self,shards,instructions,seed=20261105):
        self.instructions=json.loads(Path(instructions).read_text())
        self.seed,self.consumed=seed,0
        self.samples=[]
        manifest={'instructions_sha256':hashlib.sha256(Path(instructions).read_bytes()).hexdigest(),'shards':[]}
        for path in sorted(map(Path,shards)):
            fields={}
            with tarfile.open(path,mode='r:') as archive:
                for member in archive:
                    if not member.isfile():continue
                    key,field=member.name.split('.',1)
                    if field in ['image.jpg','action.npy','meta.json','action_token.npy']:
                        fields.setdefault(key,{})[field]=(member.offset_data,member.size)
            for key,parts in sorted(fields.items()):
                assert {'image.jpg','action.npy','meta.json'}<=set(parts),(path,key)
                self.samples.append((path,key,parts))
            with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
            manifest['shards'].append({'path':str(path.resolve()),'sha256':digest,'samples':len(fields)})
        assert self.samples
        self.manifest=manifest
        self.fingerprint=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
        self.epoch,self.order=None,None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self,index):
        path,key,parts=self.samples[index]
        payload={}
        with path.open('rb') as stream:
            for field,(offset,size) in parts.items():
                stream.seek(offset);payload[field]=stream.read(size)
                assert len(payload[field])==size
        image=Image.open(io.BytesIO(payload['image.jpg'])).convert('RGB')
        action=np.load(io.BytesIO(payload['action.npy']),allow_pickle=False)
        meta=json.loads(payload['meta.json'])
        assert action.shape==(24,20) and action.dtype==np.float32
        assert meta['sub_task_instruction_key'] in self.instructions
        sample={'key':key,'image':image,'action':action,'meta':meta}
        if 'action_token.npy' in payload:sample['action_token']=np.load(io.BytesIO(payload['action_token.npy']),allow_pickle=False)
        return sample

    def indices(self,count):
        assert isinstance(count,int) and count>0
        selected=[]
        for position in range(self.consumed,self.consumed+count):
            epoch,offset=divmod(position,len(self))
            if epoch!=self.epoch:
                self.order=list(range(len(self)))
                random.Random(self.seed+epoch).shuffle(self.order)
                self.epoch=epoch
            selected.append(self.order[offset])
        return selected

    def commit(self,count):
        assert isinstance(count,int) and count>0
        self.consumed+=count

    def state_dict(self):
        return {'seed':self.seed,'consumed':self.consumed,'samples':len(self),'dataset_fingerprint':self.fingerprint}

    def load_state_dict(self,state):
        assert set(state)=={'seed','consumed','samples','dataset_fingerprint'}
        assert (state['seed'],state['samples'],state['dataset_fingerprint'])==(self.seed,len(self),self.fingerprint)
        assert isinstance(state['consumed'],int) and state['consumed']>=0
        self.consumed=state['consumed']
        self.epoch,self.order=None,None
