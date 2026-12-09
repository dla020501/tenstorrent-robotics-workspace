"""Independent HF score-processor fixtures; no model or native math."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import inspect
import json
from pathlib import Path
import torch
from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor


def main():
    torch.set_num_threads(1);torch.manual_seed(20261105)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/repetition_penalty_reference');root.mkdir(exist_ok=True)
    cases=[]
    for kind in ['positive_flip','negative_flip','full_vocabulary']:
        vocab=152064 if kind=='full_vocabulary' else 64
        history=torch.tensor([[5,5,9,0,vocab-1]])
        for dtype in [torch.float32,torch.bfloat16]:
            raw=torch.randn(1,vocab)*3
            if kind!='full_vocabulary':
                raw.fill_(-100);raw[0,5],raw[0,7]=(10.0,9.8) if kind=='positive_flip' else (-0.4,-0.41)
            raw=raw.to(dtype)
            for penalty in [1.0,1.05,0.8]:
                expected=RepetitionPenaltyLogitsProcessor(float(penalty))(history,raw.float().clone())
                cases.append({'kind':kind,'raw':raw,'history':history,'penalty':penalty,'expected':expected,
                    'raw_id':int(raw.float().argmax()),'expected_id':int(expected.argmax())})
    changed=sum(c['raw_id']!=c['expected_id'] for c in cases)
    assert len(cases)==18 and changed>=4
    target=root/'evidence.pt';torch.save(cases,target)
    paths=[Path(__file__),Path(inspect.getfile(RepetitionPenaltyLogitsProcessor))]
    report={'passed':True,'scope':__doc__,'cpu_process_npu_access_denied':True,'npu_executions':0,
        'cases':len(cases),'raw_argmax_disagrees_with_original_processor':changed,
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths},
        'evidence_sha256':hashlib.file_digest(target.open('rb'),'sha256').hexdigest()}
    (root/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
