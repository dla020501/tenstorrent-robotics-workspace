import json
from pathlib import Path

import torch
import torch.nn.functional as F
from tt_vla_jepa.reference.action_head import ActionHead
from tt_vla_jepa.reference.weights import LazyCheckpoint


def decoder_input(cond, a, k, head, state=None):
    const = head.prepare(cond,state)
    table = head.tables[k]
    tokens = torch.cat((const.prefix_tokens, head.encode_actions(a, table)), dim=0)
    return head.dit(tokens, table, const)[-7:]


def extract_features(with_state):
    torch.set_num_threads(12)
    root = Path('/data/s2/minseok/vla-jepa/single-task')
    output = root/('state' if with_state else 'decoder')
    initial = output/'initial' if with_state else root.parent/'VLA-JEPA-Pretrain-e946c3e5'
    head = ActionHead(LazyCheckpoint(str(initial)), with_state)
    stats = json.loads(Path('/workspace/vla-jepa-base-p150/demo/harness/official_libero_action_stats.json').read_text())['action']
    amin, amax = torch.tensor(stats['min']), torch.tensor(stats['max'])
    for path in sorted(root.glob('demo_*.pt')):
        dest = output / path.with_suffix('.features').name
        if dest.exists():
            continue
        pack = torch.load(path)
        states = torch.load(output/path.with_suffix('.state').name) if with_state else None
        actions = (2 * (pack['action'] - amin)/(amax - amin) - 1).clamp(-1, 1)
        actions[..., 6] = (pack['action'][..., 6] < 0).float()
        gen = torch.Generator().manual_seed(37000 + int(path.stem[-2:]))
        xs, ys = [], []
        for i in range(0, len(actions), 8):
            cond = pack['cond'][i:i+8].float()
            target = actions[i:i+8]
            noise = torch.randn(target.shape, generator=gen)
            a = noise
            for k in range(4):
                t = k / 4
                sequence = [a, torch.lerp(noise, target, t)] if k else [a]
                for j, sample in enumerate(sequence):
                    state = None if states is None else states[i:i+8]
                    axes = (0,0,None,None,None if state is None else 0)
                    hidden = torch.vmap(decoder_input, in_dims=axes)(cond,sample,k,head,state)
                    xs.append(hidden.reshape(-1,1024).to(torch.bfloat16))
                    ys.append(((target-sample)/(1-t)).reshape(-1,7))
                    if j == 0:
                        a = a + .25 * F.linear(F.relu(F.linear(hidden, *head.dec1)), *head.dec2)
        torch.save((torch.cat(xs),torch.cat(ys)),dest)
        print(path.stem, len(torch.cat(ys)), flush=True)


if __name__ == '__main__':
    extract_features(with_state=False)
