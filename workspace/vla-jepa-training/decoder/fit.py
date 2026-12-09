import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import save_checkpoint


def prepare(root, initial):
    examples = sorted(root.glob('demo_*.features'))
    assert len(examples) == 42
    train_x, train_y, val_x, val_y = [], [], [], []
    for path in examples:
        x, y = torch.load(path)
        if int(path.stem[-2:]) < 46:
            train_x.append(x.float())
            train_y.append(y)
        else:
            val_x.append(x.float())
            val_y.append(y)
    x, y = torch.cat(train_x), torch.cat(train_y)
    xv, yv = torch.cat(val_x), torch.cat(val_y)
    prefix = 'model.action_model.action_decoder.'
    with safe_open(initial / 'model.safetensors', framework='pt') as ck:
        w1,b1,w2,b2 = [ck.get_tensor(prefix+key).float() for key in
                        ['layer1.weight','layer1.bias','layer2.weight','layer2.bias']]
    mean = x.mean(0)
    xc = x - mean
    eig, u = torch.linalg.eigh((xc.T @ xc / len(x)).double())
    projection = (u[:,-192:] / eig[-192:].clamp_min(1e-5).sqrt()).float()
    hidden = F.linear(x,w1,b1)
    scale = hidden.square().mean(0).sqrt().clamp_min(.05)
    z = F.pad(F.pad(xc @ projection,(0,1),value=1), (0,31))
    h = F.pad(F.pad(hidden / scale,(0,1),value=1), (0,31))
    b = F.pad(torch.cat((scale[:,None]*w2.T,b2[None,:])),(0,25,0,31))
    zv = F.pad(F.pad((xv-mean)@projection,(0,1),value=1),(0,31))
    hv = F.pad(F.pad(F.linear(xv,w1,b1)/scale,(0,1),value=1),(0,31))
    y = F.pad(y,(0,25))
    torch.save(dict(z=z,h=h,y=y,zv=zv,hv=hv,yv=yv,mean=mean,scale=scale,projection=projection,
                    b=b,w1=w1,b1=b1), root/'inputs.pt')


def fit(root, work, backend):
    import ttnn
    from tt_vla_jepa.ttaw.device import open_device, close_device
    data = torch.load(root/'inputs.pt')
    npu = backend == 'npu'
    ops = ttnn if npu else torch
    a = torch.zeros(224,1056)
    b = data['b'].clone()
    mask = F.pad(torch.ones(1,1024),(0,32))
    akw = {}
    if npu:
        device = open_device(device_id=0,dispatch='eth',allow_fallback=False)
        upload = dict(device=device,layout=ttnn.TILE_LAYOUT,dtype=ttnn.float32)
        akw['compute_kernel_config'] = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True)
        a,b,mask = [ttnn.from_torch(t,**upload) for t in (a,b,mask)]
        print('training', device.arch(),device.id(), flush=True)
    avg = [ops.zeros_like(a),ops.zeros_like(b)]
    sq = [ops.zeros_like(a),ops.zeros_like(b)]
    generator = torch.Generator().manual_seed(7521)
    record = {}
    best = float('inf')
    if npu:
        choice = json.loads((work/'cpu-training.json').read_text())['selected_update']
    for step in range(1,1201):
        idx = torch.randint(len(data['z']),(256,),generator=generator)
        z,h,y = (data[k][idx] for k in ('z','h','y'))
        if npu:
            z,h,y = [ttnn.from_torch(t,**upload) for t in (z,h,y)]
        pre = h + ops.matmul(z,a,**akw)
        act = ops.relu(pre)
        err = (ops.matmul(act,b,**akw) - y) * (1.0 / 256)
        dh = ops.matmul(err,ops.transpose(b,-1,-2),**akw) * ops.gt(pre,0.) * mask
        ga = ops.matmul(ops.transpose(z,-1,-2),dh,**akw)
        gb = ops.matmul(ops.transpose(act,-1,-2),err,**akw)
        for j, grad in enumerate((ga,gb)):
            avg[j] = avg[j]*.9 + grad*.1
            sq[j] = sq[j]*.999 + (grad*grad)*.001
        da = avg[0] / (ops.sqrt(sq[0]) + 1.e-6)
        db = avg[1] / (ops.sqrt(sq[1]) + 1.e-6)
        factor = (1-.999**step)**.5 / (1-.9**step)
        a = a - da*(.0015*factor)
        b = b - db*(.00035*factor)
        if step not in (200,600,1200):
            continue
        aa,bb = (ttnn.to_torch(a).clone(),ttnn.to_torch(b).clone()) if npu else (a,b)
        val = ((F.relu(data['hv']+data['zv']@aa)@bb)[:,:7]-data['yv']).square().mean().item()
        assert torch.isfinite(torch.tensor(val)), val
        record[step] = val
        print(backend,step,val,flush=True)
        if (not npu and val < best) or (npu and step == choice):
            best, chosen = val, step
            change = (data['projection']@aa[:192,:1024])*data['scale']
            prefix = 'model.action_model.action_decoder.'
            delta = {prefix+'layer1.weight': (data['w1']+change.T).contiguous().bfloat16(),
                     prefix+'layer1.bias': (data['b1']+aa[192,:1024]*data['scale']-data['mean']@change).bfloat16(),
                     prefix+'layer2.weight': (bb[:1024,:7]/data['scale'][:,None]).T.contiguous().bfloat16(),
                     prefix+'layer2.bias': bb[1024,:7].contiguous().bfloat16()}
    if npu:
        close_device(device)
    result = dict(selected_update=chosen, val_mse=record, backend=backend,
                  steps=1200, batch_size=256, seed=7521, train_rows=len(data['z']), val_rows=len(data['yv']),
                  pca_rank=192, first_layer_trainable_coordinates=193*1024, second_layer_parameters=1025*7)
    (work/(backend+'-training.json')).write_text(json.dumps(result,indent=2))
    save_file(delta,work/(backend+'.safetensors'))
    return delta


if __name__ == '__main__':
    torch.set_num_threads(8)
    root = Path('/data/s2/minseok/vla-jepa/single-task/decoder')
    initial = root.parent.parent/'VLA-JEPA-Pretrain-e946c3e5'
    work = Path(__file__).parent
    if not (root/'inputs.pt').exists():
        prepare(root,initial)
    for backend in ('cpu','npu'):
        if not (root/backend/'model.safetensors').exists():
            delta = fit(root,work,backend)
            save_checkpoint(initial,root/backend,delta)
