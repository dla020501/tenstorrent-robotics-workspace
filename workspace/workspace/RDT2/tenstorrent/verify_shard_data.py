"""Raw shard preprocessing, epoch coverage and exact sampler continuation, CPU only."""
import json
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import numpy as np
import torch
from transformers import AutoProcessor
from rdt.dataset import collate_fn
from tenstorrent.shard_data import RobotShardStream


def main():
    torch.set_num_threads(4)
    assets=Path('/data/s2/minseok/rdt2-assets')
    data=RobotShardStream(sorted((assets/'bimanual_ur5e/shards').glob('*.tar')),assets/'bimanual_ur5e/instructions.json')
    assert len(data)==3784
    order=data.indices(len(data));assert len(set(order))==len(data) and set(order)==set(range(len(data)))
    assert data.indices(64)==order[:64] and data.consumed==0
    data.commit(len(data)-17);state=data.state_dict();expected=data.indices(64)
    restored=RobotShardStream(sorted((assets/'bimanual_ur5e/shards').glob('*.tar')),assets/'bimanual_ur5e/instructions.json')
    restored.load_state_dict(state);assert restored.indices(64)==expected
    restored.commit(64);data.commit(64);assert restored.indices(128)==data.indices(128)
    sizes=set()
    for index in range(len(data)):
        sample=data[index]
        assert np.isfinite(sample['action']).all()
        sizes.add(sample['image'].size)
    assert sizes=={(768,384)},sizes
    fixture=torch.load('outputs/tenstorrent/real_fixture/evidence.pt',weights_only=True)['samples']
    prepared=torch.load('outputs/tenstorrent/real_fixture/qwen_inputs.pt',weights_only=True)['samples']
    processor=AutoProcessor.from_pretrained(assets/'qwen_processor',padding_side='left',use_fast=True,local_files_only=True)
    lookup={key:i for i,(_,key,_) in enumerate(data.samples)}
    for record,reference in zip(fixture,prepared):
        sample=data[lookup[record['key']]]
        assert np.array_equal(np.asarray(sample['image']),record['image'].numpy())
        assert torch.equal(torch.from_numpy(sample['action']),record['actions_raw'][0])
        batch=collate_fn([sample],processor,data.instructions,image_corruption=False,state_dim=20)
        assert torch.equal(batch['states'],record['state'])
        assert all(torch.equal(value,reference['inputs'][name]) for name,value in batch['vision_language_model_inputs'].items())
    report={'passed':True,'npu_executions':0,'scope':__doc__,'samples':len(data),'full_epoch_unique_coverage':True,
        'peek_does_not_commit':True,'cross_epoch_resume_exact':True,'original_collator_fixture_inputs_exact':True,
        'all_3784_raw_samples_decoded_and_finite':True,'image_sizes':[list(size) for size in sizes],
        'dataset_fingerprint':data.fingerprint,'dataset_manifest':data.manifest}
    output=assets/'evidence/shard_data';output.mkdir(exist_ok=True);(output/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
