"""Paired public-port predictions on 70 unseen teacher frames, plus closed-loop rollouts."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def evaluate(run):
    import hashlib
    sys.path.insert(0,str(run.parent/'port/code'))
    os.environ['TT_VISIBLE_DEVICES'] = '5'
    os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/state/rdt2/metal-runtime-36dc937'
    from tt_rdt2 import RDT2FM

    assets = run.parents[2]
    dataset = assets/'evidence/cpu_reactive_teacher_20261108/sim_dataset'
    samples = json.loads((dataset/'collection.json').read_text())['accepted_samples']
    heldout = [s for s in samples if s['split'] == 'heldout']
    protocol = json.loads((run/'protocol.json').read_text())
    train_seeds = {int(k.split('_')[0]) for batch in protocol['train_keys'] for k in batch}
    eval_seeds = set(protocol['rollout_seeds'])
    assert not train_seeds.intersection(s['seed'] for s in heldout)
    assert train_seeds.isdisjoint(eval_seeds) and eval_seeds.isdisjoint(s['seed'] for s in heldout)
    original = Path(Path('outputs/tenstorrent/checkpoint/weights_path.txt').read_text().strip()).parent
    dirs = dict(vlm=str(assets/'rdt2_vq'),normalizer=str(assets/'rvq'),processor=str(assets/'qwen_processor'))
    prior = json.loads((run.parent/'pubroll.json').read_text())['episodes']
    instruction = json.loads((dataset/'instructions.json').read_text())['sim_two_arm_lift']
    result = {'train_run':str(run), 'heldout_keys':[s['key'] for s in heldout], 'models':{}}
    torch.set_num_threads(4)
    for label, expert in [('public',original),('trained',run/'expert')]:
        dirs['expert'] = str(expert)
        with RDT2FM.from_pretrained(dispatch='worker',weights_dirs=dirs,local_files_only=True,log_fn=print) as model:
            differences = []
            for i, sample in enumerate(heldout):
                with Image.open(dataset/sample['key']/'image.jpg') as f:
                    rgb = np.asarray(f.convert('RGB'))
                actions = model([rgb[:,:384],rgb[:,384:]],instruction,state=np.zeros(20,np.float32),seed=20261124+i).actions
                assert np.isfinite(actions).all()
                differences.append(actions-np.load(dataset/sample['key']/'action.npy'))
            err = np.stack(differences).astype(np.float64)
            metrics = {}
            for group,indices,scale in [('xyz_rmse_mm',[0,1,2,10,11,12],1000),
                    ('rotation6d_rmse',[3,4,5,6,7,8,13,14,15,16,17,18],1),('grip_rmse_mm',[9,19],1000)]:
                metrics[group] = float(np.sqrt(np.square(err[:,:,indices]).mean())*scale)
            result['models'][label] = dict(heldout=metrics)
            print(label,metrics,flush=True)
            if label=='public':
                result['models'][label]['historical_episodes'] = prior
                continue
            episodes = []
            with (run/'physics.log').open('w') as log, subprocess.Popen(
                    ['/workspace/workspace/.venv/bin/python','-u','-m','experiments.rdt2_sim.paper_camera_worker'],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True) as sim:
                for seed in protocol['rollout_seeds']:
                    sim.stdin.write(json.dumps(dict(command='reset',seed=seed,label=run.name))+'\n')
                    sim.stdin.flush()
                    obs = json.loads(sim.stdout.readline())
                    first_img = Path(obs['image'])
                    old = next(r for r in prior if r['seed']==seed)
                    assert hashlib.sha256(first_img.read_bytes()).hexdigest()==old['initial_image_sha256']
                    assert obs['metrics']['initial_state_qpos']==old['initial_state_qpos']
                    query = 0
                    while not obs['done']:
                        with Image.open(obs['image']) as f:
                            rgb = np.asarray(f.convert('RGB'))
                        noise = torch.randn((1,24,20),generator=torch.Generator().manual_seed(
                            20261118+seed*1000+query)).bfloat16().float()
                        act = model._m([rgb[:,:384],rgb[:,384:]],instruction,state=np.zeros(20,np.float32),
                                       noise=noise)['action']
                        assert torch.isfinite(act).all()
                        sim.stdin.write(json.dumps(dict(command='chunk',actions=act.tolist()))+'\n')
                        sim.stdin.flush()
                        obs=json.loads(sim.stdout.readline())
                        query+=1
                    episodes.append(dict(obs['metrics'],video=str(first_img.parent/'rollout.mp4')))
                    print('rollout',seed,episodes[-1]['steps'],episodes[-1]['stable_success'],flush=True)
                sim.stdin.write('{"command":"close"}\n');sim.stdin.flush()
                assert sim.wait()==0
            result['models'][label]['episodes']=episodes
    (run/'evaluation.json').write_text(json.dumps(result,indent=2)+'\n')
