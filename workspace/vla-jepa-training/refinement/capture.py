import json
from pathlib import Path

import torch
import ttnn
from tt_vla_jepa.reference.action_head import ActionHead
from tt_vla_jepa.reference.weights import LazyCheckpoint
from tt_vla_jepa.tt.mk_expert.program import ExpertMK
from tt_vla_jepa.tt.ops import host_tensor, to_dev
from tt_vla_jepa.ttaw.device import close_device, open_device


def main():
    torch.set_num_threads(6)
    root = Path('/data/s2/minseok/vla-jepa/single-task')
    initial = root.parent / 'VLA-JEPA-Pretrain-e946c3e5'
    head = ActionHead(LazyCheckpoint(str(initial)), False)
    device = open_device(device_id=0, dispatch='eth', allow_fallback=False)
    expert = ExpertMK(device, head, False)
    cond = to_dev(torch.zeros(1,1,32,2048), device)
    nz = torch.zeros(1,1,32,32)
    noise = to_dev(nz, device, 'fp32')
    out = to_dev(nz, device, 'fp32')
    stats = json.loads(Path('/workspace/vla-jepa-base-p150/demo/harness/official_libero_action_stats.json').read_text())['action']
    amin, amax = torch.tensor(stats['min']), torch.tensor(stats['max'])
    for path in sorted(root.glob('demo_*.pt')):
        dest = root / 'refinement' / path.with_suffix('.features').name
        if dest.exists():
            continue
        pack = torch.load(path)
        actions = (2 * (pack['action'] - amin)/(amax - amin) - 1).clamp(-1, 1)
        actions[..., 6] = (pack['action'][..., 6] < 0).float()
        gen = torch.Generator().manual_seed(70000 + int(path.stem[-2:]))
        xs, ys = [], []
        max_diff = 0.
        for obs, target in zip(pack['cond'], actions):
            ttnn.copy_host_to_device_tensor(host_tensor(obs.reshape(1,1,32,2048)), cond)
            for _ in range(3):
                a = torch.randn(7, 7, generator=gen)
                nz[0,0,:7,:7] = a
                ttnn.copy_host_to_device_tensor(host_tensor(nz, 'fp32'), noise)
                expert.run(cond, noise, None, out)
                dbg = ttnn.to_torch(expert.dbg).reshape(32, 168, 32).transpose(0,1).contiguous()
                velocity = dbg[:4,:7,:7]
                tiles = dbg[40:]
                raw = torch.stack((tiles[:,:16,:16], tiles[:,:16,16:]), dim=1).contiguous().view(torch.bfloat16)
                faces = raw.reshape(4,32,2,2,16,16)
                hidden = faces.permute(0,2,4,1,3,5).reshape(4,32,1024)[:,:7]
                err = torch.max(torch.abs(hidden.float() @ head.dec2[0].T + head.dec2[1] - velocity)).item()
                assert err < .07, err
                max_diff = max(max_diff, err)
                for k in range(4):
                    xs.append(hidden[k])
                    ys.append((target - a) / (1-k/4))
                    a = a + .25 * velocity[k]
        torch.save((torch.cat(xs).clone(), torch.cat(ys)), dest)
        link = root / 'refinement' / path.name
        if not link.exists():
            link.symlink_to(path)
        print(path.stem, len(xs)*7, max_diff, flush=True)
    close_device(device)


if __name__ == '__main__':
    main()
