import hashlib
import struct
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from compare_results import compare


if __name__ == '__main__':
    work=Path(__file__).parent
    area=Path('/data/s2/minseok/vla-jepa/single-task/state')
    initial=area/'initial'/'model.safetensors'
    report=dict(state_input=json.loads((work/'input.json').read_text()),original_checkpoint=str(initial.resolve()),
                initial_rollout=json.loads((work/'initial/summary.json').read_text())['total'],
                decoder_training=compare(work,initial),encoder_training=compare(work/'encoder',initial))
    for condition in ('cpu','npu'):
        with safe_open(area/'encoder'/condition/'model.safetensors',framework='pt') as updated:
            for delta_path in (work/(condition+'.safetensors'),work/'encoder'/(condition+'.safetensors')):
                assert all(torch.equal(updated.get_tensor(k),v) for k,v in load_file(delta_path).items())
    for label, trained in [('decoder_training',work),('encoder_training',work/'encoder')]:
        reference={}
        for path in sorted((trained/'cpu-inference').glob('*/episodes.jsonl')):
            for line in path.read_text().splitlines():
                r=json.loads(line)
                ref=report[label]['runs']['cpu']['episodes'][str(r['episode'])]
                assert r['first_call']['state']==ref['state'] and r['first_call']['seed']==ref['noise_seed']
                reference[str(r['episode'])]=dict(success=r['success'],steps=r['policy_steps'])
        assert len(reference)==10
        report[label]['cpu_training_cpu_reference_rollouts']=reference
    keys=set(load_file(work/'cpu.safetensors'))|set(load_file(work/'encoder/cpu.safetensors'))
    digests={}
    for name,ck in [('pretrain',initial),('cpu',area/'encoder/cpu/model.safetensors'),('npu',area/'encoder/npu/model.safetensors')]:
        with ck.open('rb') as f:
            n=struct.unpack('<Q',f.read(8))[0]
            header=json.loads(f.read(n))
            intervals=sorted((8+n+header[k]['data_offsets'][0],8+n+header[k]['data_offsets'][1]) for k in keys)
            f.seek(0)
            digest=hashlib.sha256()
            for lo,hi in intervals+[(ck.stat().st_size,ck.stat().st_size)]:
                while f.tell()<lo:
                    digest.update(f.read(min(8*1024**2,lo-f.tell())))
                f.seek(hi)
            digests[name]=digest.hexdigest()
    assert len(set(digests.values()))==1
    report['frozen_parameter_bytes_sha256']=digests
    (work/'comparison.json').write_text(json.dumps(report,indent=2))
