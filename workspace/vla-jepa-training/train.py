import json
import struct
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file


def prepare(root, initial):
    paths = sorted(root.glob('demo_*.features'))
    assert {p.stem for p in paths} == {p.stem for p in root.glob('demo_*.pt')}
    xs, ys, xv, yv = [], [], [], []
    for path in paths:
        x, y = torch.load(path)
        if int(path.stem[-2:]) < 46:
            xs.append(x.float())
            ys.append(y)
        else:
            xv.append(x.float())
            yv.append(y)
    x, y = torch.cat(xs), torch.cat(ys)
    xv, yv = torch.cat(xv), torch.cat(yv)
    key = 'model.action_model.action_decoder.layer2.'
    with safe_open(initial / 'model.safetensors', framework='pt') as ck:
        w = ck.get_tensor(key + 'weight').T.float()
        b = ck.get_tensor(key + 'bias').float()
    mean = x.mean(0)
    xc = x - mean
    cov = xc.T @ xc / len(x)
    eig, u = torch.linalg.eigh(cov.double())
    scale = (eig.clamp_min(0) + 0.01 * eig.mean()).sqrt().float()
    u = u.float()
    transform = u / scale
    xw = F.pad(xc @ transform, (0, 1), value=1)
    init = torch.cat((scale[:, None] * (u.T @ w), (mean @ w + b)[None]))
    data = dict(x=F.pad(xw, (0, 31, 0, -len(x) % 512)), y=F.pad(y, (0, 25, 0, -len(x) % 512)),
                init=F.pad(init, (0, 25, 0, 31)), rows=len(x), transform=transform, mean=mean,
                xv=xv, yv=yv, train=[p.stem for p in paths if int(p.stem[-2:]) < 46],
                validation=[p.stem for p in paths if int(p.stem[-2:]) >=46])
    assert torch.max(torch.abs((x[:64] @ w + b) - (xw[:64] @ init))) < 0.001
    torch.save(data, root / 'training.pt')


def train(root, backend, work):
    from tt_vla_jepa.ttaw.device import open_device
    import ttnn
    d = torch.load(root / 'training.pt')
    w = d['init'].clone()
    x, y = d['x'], d['y']
    rate = .7 / d['rows']
    loss = []
    if backend == 'cpu':
        for _ in range(10):
            grad = torch.zeros_like(w)
            total = 0.
            for a, b in zip(x.split(512), y.split(512)):
                err = a @ w - b
                grad += a.T @ err
                total += float(err[:, :7].square().sum())
            w -= rate * grad
            loss.append(total / (7*d['rows']))
    else:
        device = open_device(device_id=0, dispatch='eth', allow_fallback=False)
        kw = dict(device=device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        cfg = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
                                              math_approx_mode=False, fp32_dest_acc_en=True)
        print('NPU training', device.arch(), device.id(), flush=True)
        weight = ttnn.from_torch(w, **kw)
        batches = [(ttnn.from_torch(a.contiguous(), **kw), ttnn.from_torch(a.T.contiguous(), **kw),
                    ttnn.from_torch(b.contiguous(), **kw)) for a,b in zip(x.split(512), y.split(512))]
        for epoch in range(10):
            grad = ttnn.zeros_like(weight)
            total = 0.
            for a, at, b in batches:
                err = ttnn.subtract(ttnn.matmul(a, weight, compute_kernel_config=cfg), b)
                grad = ttnn.add(grad, ttnn.matmul(at, err, compute_kernel_config=cfg))
                total += float(ttnn.to_torch(err)[:, :7].square().sum())
            weight = ttnn.subtract(weight, ttnn.multiply(grad, rate))
            loss.append(total / (7*d['rows']))
        w = ttnn.to_torch(weight).clone()
        ttnn.close_device(device)
    assert torch.isfinite(w).all()
    key = 'model.action_model.action_decoder.layer2.'
    matrix = d['transform'] @ w[:1024, :7]
    bias = w[1024, :7] - d['mean'] @ matrix
    delta = {key+'weight': matrix.T.contiguous().bfloat16(), key+'bias': bias.bfloat16()}
    val = ((d['xv'] @ delta[key+'weight'].float().T + delta[key+'bias'].float() - d['yv'])**2).mean()
    save_file(delta, work / (backend + '.safetensors'))
    metrics = dict(backend=backend, optimizer='full-batch gradient descent in whitened coordinates',
                   updates=10, learning_rate=.7, train_rows=d['rows'], validation_rows=len(d['xv']),
                   train_episodes=d['train'], validation_episodes=d['validation'], loss_before_updates=loss,
                   val_flow_mse_bf16=float(val), trainable=7175)
    (work / (backend + '-training.json')).write_text(json.dumps(metrics, indent=2))
    print(metrics, flush=True)
    return delta


def save_checkpoint(initial, root, delta):
    root.mkdir(exist_ok=True)
    for p in initial.iterdir():
        if p.is_file() and p.name != 'model.safetensors' and not (root / p.name).exists():
            (root / p.name).symlink_to(p)
    temp = root / 'model.safetensors.partial'
    subprocess.run(['cp', '--reflink=auto', str(initial / 'model.safetensors'), str(temp)], check=True)
    with temp.open('r+b') as out:
        n = struct.unpack('<Q', out.read(8))[0]
        header = json.loads(out.read(n))
        for key, tensor in delta.items():
            start, end = header[key]['data_offsets']
            assert header[key]['dtype'] == 'BF16' and end-start == tensor.numel()*2
            out.seek(8+n+start)
            out.write(tensor.view(torch.uint8).numpy().tobytes())
    temp.replace(root / 'model.safetensors')


if __name__ == '__main__':
    torch.set_num_threads(8)
    root = Path('/data/s2/minseok/vla-jepa/single-task')
    initial = root.parent / 'VLA-JEPA-Pretrain-e946c3e5'
    if not (root / 'training.pt').exists():
        prepare(root, initial)
    for backend in ('cpu', 'npu'):
        if not (root / backend / 'model.safetensors').exists():
            delta = train(root, backend, Path(__file__).parent)
            save_checkpoint(initial, root / backend, delta)
            break
