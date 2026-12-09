import json
from pathlib import Path

import torch
import torch.nn.functional as F
from tt_vla_jepa.reference.action_head import ActionHead
from tt_vla_jepa.reference.weights import LazyCheckpoint


def hidden(cond, action, step, head):
    const = head.prepare(cond)
    table = head.tables[step]
    tokens = torch.cat((const.prefix_tokens, head.encode_actions(action, table)), dim=0)
    out = head.dit(tokens, table, const)
    return F.relu(F.linear(out[-7:], *head.dec1))


def main():
    root = Path('/data/s2/minseok/vla-jepa/single-task')
    torch.set_num_threads(12)
    head = ActionHead(LazyCheckpoint(str(root.parent / 'VLA-JEPA-Pretrain-e946c3e5')), False)
    stats = json.loads(Path('/workspace/vla-jepa-base-p150/demo/harness/official_libero_action_stats.json').read_text())['action']
    amin, amax = torch.tensor(stats['min']), torch.tensor(stats['max'])
    for path in sorted(root.glob('demo_*.pt')):
        dest = path.with_suffix('.features')
        if dest.exists():
            continue
        demo = torch.load(path)
        actions = (2 * (demo['action'] - amin) / (amax - amin) - 1).clamp(-1, 1)
        actions[..., 6] = (demo['action'][..., 6] < 0).float()
        generator = torch.Generator().manual_seed(73400 + int(path.stem[-2:]))
        xs, ys = [], []
        for k in range(4):
            noise = torch.randn(actions.shape, generator=generator)
            noisy = torch.lerp(noise, actions, k / 4)
            for i in range(0, actions.shape[0], 8):
                x = torch.vmap(hidden, in_dims=(0, 0, None, None))(demo['cond'][i:i+8].float(), noisy[i:i+8], k, head)
                xs.append(x.reshape(-1, 1024).to(torch.bfloat16))
            ys.append((actions - noise).reshape(-1, 7))
        torch.save((torch.cat(xs), torch.cat(ys)), dest)
        print('features', path.stem, sum(len(x) for x in xs), flush=True)


if __name__ == '__main__':
    main()
