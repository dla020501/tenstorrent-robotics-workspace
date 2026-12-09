"""Run the pinned Hugging Face FM checkpoint in four closed-loop scenes on one Blackhole."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from PIL import Image


def main():
    assets = Path('/data/s2/minseok/rdt2-assets')
    port_run = assets/'evidence/changh95_p150_20261124'
    out = Path(tempfile.mkdtemp(prefix='public_multitask_',dir=port_run))
    print(out,flush=True)
    repo = Path(__file__).resolve().parents[1]
    pci = sorted((p.resolve().parent.parent.name,int(p.name.split('!')[-1]))
                 for p in Path('/sys/class/tenstorrent').glob('tenstorrent!*'))
    os.environ['TT_VISIBLE_DEVICES'] = str(next(i for i,(_,n) in enumerate(pci) if n==5))
    os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/state/rdt2/metal-runtime-36dc937'
    sys.path.insert(0,str(port_run/'port/code'))
    from tt_rdt2 import RDT2FM
    from tt_rdt2.reference.config import EXPERT_REPO, EXPERT_REVISION, VLM_REVISION

    hub = Path('/workspace/state/cache/huggingface/hub')
    expert = hub/('models--'+EXPERT_REPO.replace('/', '--'))/'snapshots'/EXPERT_REVISION
    with (expert/'pytorch_model.bin').open('rb') as weight:
        expert_sha256 = hashlib.file_digest(weight,'sha256').hexdigest()
    assert expert_sha256 == 'fbdbce79fc2448432093cab2215b4f3e4e68bca0807d86f212631fbbba38106c'

    instructions = dict(lift='Lift the pot with both hands.', pour='Pour water from the plastic bottle into the cup',
                        stack='Stack the cups on the table one by one together',fold='Fold the towel neatly')
    dirs = dict(expert=str(expert),vlm=str(assets/'rdt2_vq'),normalizer=str(assets/'rvq'),
                processor=str(assets/'qwen_processor'))
    seed = 1201
    report = dict(checkpoint=str(expert),device='/dev/tenstorrent/5',seed=seed,instructions=instructions,
                  horizon=600,control_hz=30,physics='MuJoCo',episodes={},
                  expert_repo=EXPERT_REPO,expert_revision=EXPERT_REVISION,expert_sha256=expert_sha256,
                  vlm_revision=VLM_REVISION,local_finetune_steps=0)
    torch.set_num_threads(4)
    with RDT2FM.from_pretrained(dispatch='worker',weights_dirs=dirs,local_files_only=True,log_fn=print) as model:
        for task,instruction in instructions.items():
            with (out/f'{task}.log').open('w') as log, subprocess.Popen(
                    [str(repo.parent/'.venv/bin/python'),'-u','-m','experiments.rdt2_sim.multitask_video_worker'],
                    cwd=repo,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True) as sim:
                request = dict(task=task,seed=seed,folder=str(out/task))
                query = 0
                while True:
                    sim.stdin.write(json.dumps(request)+'\n')
                    sim.stdin.flush()
                    line = sim.stdout.readline()
                    if not line:
                        raise RuntimeError((out/f'{task}.log').read_text()[-4000:])
                    obs = json.loads(line)
                    if 'image' not in obs:
                        break
                    with Image.open(obs['image']) as f:
                        rgb = np.asarray(f.convert('RGB'))
                    noise = torch.randn((1,24,20),generator=torch.Generator().manual_seed(
                        20261118+seed*1000+query)).bfloat16().float()
                    act = model._m([rgb[:,:384],rgb[:,384:]],instruction,state=np.zeros(20,np.float32),
                                   noise=noise)['action']
                    assert tuple(act.shape)==(24,20) and torch.isfinite(act).all()
                    request = {'actions':act.tolist()}
                    query += 1
                assert sim.wait()==0 and query==obs['queries']==25
                report['episodes'][task] = obs
                (out/'report.json').write_text(json.dumps(report,indent=2))
                print(task,obs,flush=True)


if __name__=='__main__':
    main()
