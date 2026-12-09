import json
from pathlib import Path

import h5py
import numpy as np
import torch
from safetensors.torch import load_file, save_file


def main():
    root = Path('/data/s2/minseok/vla-jepa/single-task')
    public = root.parent/'VLA-JEPA-Pretrain-e946c3e5'
    initial = root/'state'/'initial'
    initial.mkdir(exist_ok=True)
    dataset = '/data/libero/libero_goal/open_the_middle_drawer_of_the_cabinet_demo.hdf5'
    state = {}
    with h5py.File(dataset) as f:
        for path in sorted(root.glob('demo_*.pt')):
            ep = int(path.stem[-2:])
            obs = f['data'][f'demo_{ep}']['obs']
            raw = np.concatenate((obs['ee_states'][:],obs['gripper_states'][:]), axis=1)
            state[ep] = torch.from_numpy(raw).float()
    frames = torch.cat([v for k,v in state.items() if 8 <= k < 46])
    mean = frames.mean(0)
    std = frames.std(0, unbiased=False).clamp_min(.01)
    for ep, raw in state.items():
        idx = torch.load(root/f'demo_{ep:02}.pt')['indices']
        torch.save((raw[idx]-mean)/(std+1e-8),root/'state'/f'demo_{ep:02}.state')
    config = json.loads((public/'config.json').read_text())
    config['input_features'] = {'observation.images.image':{'type':'VISUAL','shape':[3,224,224]},
                                'observation.images.image2':{'type':'VISUAL','shape':[3,224,224]},
                                'observation.state':{'type':'STATE','shape':[8]}}
    (initial/'config.json').write_text(json.dumps(config,indent=2))
    stats = json.loads(Path('/workspace/vla-jepa-base-p150/demo/harness/official_libero_action_stats.json').read_text())['action']
    for p in public.iterdir():
        dest = initial/p.name
        if not p.is_file() or p.name=='config.json':
            continue
        if p.name.startswith('policy_') and p.suffix == '.safetensors':
            t=load_file(p)
            for key,value in [('mean',mean),('std',std),('min',frames.amin(0)),('max',frames.amax(0)),
                              ('q01',frames.quantile(.01,dim=0)),('q99',frames.quantile(.99,dim=0))]:
                t['observation.state.'+key] = value
            t['action.min'] = torch.tensor(stats['min'])
            t['action.max'] = torch.tensor(stats['max'])
            save_file(t,dest)
        elif not dest.exists():
            dest.symlink_to(p)
    (Path(__file__).parent/'input.json').write_text(json.dumps(dict(train_episodes=list(range(8,46)),frames=len(frames),
        state='eef position xyz, eef rotation axis-angle xyz, left and right finger qpos',mean=mean.tolist(),
        std=std.tolist(),std_floor=.01,source_weights=str(public/'model.safetensors')),indent=2))


if __name__ == '__main__':
    main()
