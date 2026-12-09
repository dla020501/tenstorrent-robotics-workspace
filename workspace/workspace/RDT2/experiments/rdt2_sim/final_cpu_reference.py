"""Independent original CPU first-action references for the five final-test seeds."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
from pathlib import Path
import torch
from PIL import Image
from experiments.rdt2_sim.evaluate_cpu_policy import OriginalCPUPolicy


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108')
    registration=json.loads((root/'final_test_registration.json').read_text());assert registration['completed']
    training=json.loads((root/'short_yaw_run/sim_training.json').read_text());assert training['completed']
    policy=OriginalCPUPolicy('sim_finetuned_short_yaw');cases=[]
    for fixture in registration['cases']:
        image=Path(fixture['image']);assert hashlib.file_digest(image.open('rb'),'sha256').hexdigest()==fixture['image_sha256']
        noise=torch.randn((1,24,20),generator=torch.Generator().manual_seed(20261108+fixture['seed']*1000))
        actions=policy.predict(Image.open(image).convert('RGB'),fixture['instruction'],noise)
        normalized=policy.normalizer['action'].normalize(actions).reshape(1,24,20)
        cases.append({**fixture,'noise':noise,'actions':actions,'normalized':normalized})
    target=root/'short_yaw_final_cpu_reference.pt';torch.save(cases,target)
    report={'completed':True,'scope':__doc__,'npu_executions':0,'cpu_process_npu_access_denied':True,
        'trained_weights':training['trained_weights'],'seeds':registration['seeds'],'cases':len(cases),
        'normalized_output':'Original CPU physical outputs re-normalized for comparison; final gate remains atol/rtol0.04,relativeL2<=0.03',
        'evidence_sha256':hashlib.file_digest(target.open('rb'),'sha256').hexdigest(),
        'registration_sha256':hashlib.file_digest((root/'final_test_registration.json').open('rb'),'sha256').hexdigest(),
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in [Path(__file__),Path('experiments/rdt2_sim/evaluate_cpu_policy.py'),Path('models/rdt_runner.py'),*Path('models/rdt').glob('*.py')]}}
    (root/'short_yaw_final_cpu_reference.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Independent original CPU final-seed first actions complete',flush=True)


if __name__=='__main__':main()
