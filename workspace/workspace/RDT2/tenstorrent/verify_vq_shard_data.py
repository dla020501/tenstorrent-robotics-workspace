"""Original VQ collation and teacher-forced metadata over the real shard."""
import hashlib
import io
import json
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import numpy as np
import torch
from transformers import AutoProcessor
from tenstorrent.shard_data import RobotShardStream
from tenstorrent.vq_data import original_vq_collator


def main():
    torch.set_num_threads(4)
    assets=Path('/data/s2/minseok/rdt2-assets');root=assets/'bimanual_ur5e'
    data=RobotShardStream(sorted((root/'shards').glob('*.tar')),root/'instructions.json')
    processor=AutoProcessor.from_pretrained(assets/'qwen_processor',padding_side='left',use_fast=True,local_files_only=True)
    processor.tokenizer.add_tokens(['<action>'],special_tokens=True)
    collate=original_vq_collator(processor,data.instructions)
    reference=torch.load(assets/'evidence/vq_training_inputs/evidence.pt',weights_only=True)['samples']
    lookup={key:i for i,(_,key,_) in enumerate(data.samples)}
    for record in reference:
        actual=collate([data[lookup[record['key']]]])
        assert set(actual)==set(record['inputs'])
        assert all(torch.equal(value,record['inputs'][name]) for name,value in actual.items())
    token_min,token_max=2**31,-1
    representatives={}
    for index,(path,key,parts) in enumerate(data.samples):
        with path.open('rb') as stream:
            offset,size=parts['action_token.npy'];stream.seek(offset)
            tokens=np.load(io.BytesIO(stream.read(size)),allow_pickle=False)
            offset,size=parts['meta.json'];stream.seek(offset);meta=json.loads(stream.read(size))
        assert tokens.shape==(27,) and tokens.dtype==np.int16 and bool((tokens>=0).all()),key
        token_min=min(token_min,int(tokens.min()));token_max=max(token_max,int(tokens.max()))
        representatives.setdefault(data.instructions[meta['sub_task_instruction_key']],index)
    assert 0<=processor.tokenizer.vocab_size-1-token_max<processor.tokenizer.vocab_size-token_min<=151936
    forms=[]
    for instruction,index in representatives.items():
        raw=collate([data[index]])
        length=raw['input_ids'].shape[-1];padded=32*((length+31)//32)
        assert padded in [416,448],(instruction,length)
        indices=torch.where(raw['labels'][0,1:]!=-100)[0]
        assert torch.equal(indices,torch.arange(indices[0],indices[-1]+1))
        forms.append({'instruction':instruction,'length':length,'padded':padded,'supervised_tokens':indices.numel()})
    samples=[data[i] for i in data.indices(2)]
    raw=collate(samples)
    counts=[int((collate([data[i]])['labels'][:,1:]!=-100).sum()) for i in data.indices(2)]
    assert sum(counts)==int((raw['labels'][:,1:]!=-100).sum())
    report={'passed':True,'npu_executions':0,'samples':len(data),'token_length':27,'negative_tokens':0,
        'raw_token_range':[token_min,token_max],'original_three_fixture_inputs_exact':True,
        'unique_instruction_forms':forms,'batch_supervised_token_count_matches_sum':True,
        'dataset_fingerprint':data.fingerprint,'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path('tenstorrent/vq_data.py'),Path('tenstorrent/shard_data.py'),Path('train.py')]}}
    output=assets/'evidence/vq_shard_data';output.mkdir(exist_ok=True)
    (output/'result.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
