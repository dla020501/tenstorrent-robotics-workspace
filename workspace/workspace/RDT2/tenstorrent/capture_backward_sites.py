"""CPU-only capture of actual failing FM attention/normalization sites.

Replays original inputs, without changing the attention backend or seeds.
Recorded upstream gradients allow isolated native VJPs without running the
whole pretrained expert on hardware for each diagnostic.
"""
import json
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from models.rdt_runner import RDTRunner


class SDPARecorder:
    def __init__(self, original):
        self.original = original
        self.calls = []

    def __call__(self, query, key, value, **kwargs):
        output = self.original(query, key, value, **kwargs)
        if kwargs['attn_mask'] is None:
            output.retain_grad()
            self.calls.append((query.detach(), key.detach(), value.detach(), output))
        return output


def capture_norm(module, inputs, output):
    inputs[0].retain_grad()
    output.retain_grad()
    module.captured = (inputs[0], output)


def main():
    torch.set_num_threads(4)
    source = Path('outputs/tenstorrent/checkpoint')
    metadata = json.loads((source / 'source.json').read_text())
    cfg = metadata['config']
    weights = torch.load((source / 'weights_path.txt').read_text(), weights_only=True, mmap=True, map_location='cpu')
    sites, records = [], []
    for fixture, path in [('synthetic', 'outputs/tenstorrent/fm_device/cpu_evidence.pt'),
                          ('real', 'outputs/tenstorrent/real_fixture/fm_inputs.pt')]:
        e = torch.load(path, weights_only=True, map_location='cpu')
        model = RDTRunner(cfg['action_dim'], cfg['pred_horizon'],
            {key: cfg[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']},
            cfg['act_pos_emb_config'], state_dim=cfg['state_dim'], dtype=torch.bfloat16)
        model.load_state_dict({name: value.to(torch.bfloat16) for name, value in weights.items()}, strict=True, assign=True)
        norms = {f'block_{i}.{suffix}': module for i in [0, 1]
                 for suffix, module in [('attn_norm', model.model.blocks[i].attn_norm),
                                        ('norm_q', model.model.blocks[i].attn.norm_q),
                                        ('norm_k', model.model.blocks[i].attn.norm_k)]}
        for module in norms.values():
            module.register_forward_hook(capture_norm)
        original = torch.nn.functional.scaled_dot_product_attention
        recorder = SDPARecorder(original)
        torch.nn.functional.scaled_dot_product_attention = recorder
        t = e['timestep'].reshape(1, 1, 1)
        noisy = (e['actions'] * t + e['noise'] * (1-t)).to(torch.bfloat16)
        prediction = model.predict_velocity(None, e['cache'], e['mask'], None, e['state'], noisy, e['timestep'])
        loss = torch.nn.functional.mse_loss(prediction.float(), (e['actions']-e['noise']).float())
        loss.backward()
        torch.nn.functional.scaled_dot_product_attention = original
        if fixture == 'synthetic':
            assert torch.equal(prediction, e['expected_forward'])
        for name, module in norms.items():
            x, out = module.captured
            local_x = x.detach().clone().requires_grad_()
            local_out = module(local_x)
            dx, dw = torch.autograd.grad(local_out, (local_x, module.weight), out.grad)
            assert torch.equal(dw, module.weight.grad)
            sites.append({'fixture': fixture, 'site': name, 'kind': 'rms_gain',
                          'x': x.detach().clone(), 'seed': out.grad.detach().clone(),
                          'weight': module.weight.detach().clone(), 'expected': out.detach().clone(),
                          'dx': dx.detach().clone(), 'dw': dw.detach().clone()})
        assert len(recorder.calls) == cfg['rdt']['depth']
        for i in [0, 1]:
            q, k, v, out = recorder.calls[i]
            assert torch.equal(k[:, ::2], k[:, 1::2]) and torch.equal(v[:, ::2], v[:, 1::2])
            values = [q.detach().requires_grad_(), k[:, ::2].detach().requires_grad_(), v[:, ::2].detach().requires_grad_()]
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                flash = original(values[0], values[1].repeat_interleave(2, 1), values[2].repeat_interleave(2, 1))
            assert torch.equal(flash, out)
            flash_grads = torch.autograd.grad(flash, values, out.grad)
            with sdpa_kernel(SDPBackend.MATH):
                math = original(values[0], values[1].repeat_interleave(2, 1), values[2].repeat_interleave(2, 1))
            math_grads = torch.autograd.grad(math, values, out.grad)
            sites.append({'fixture': fixture, 'site': f'block_{i}.sdpa', 'kind': 'sdpa',
                          'inputs': [x.detach().clone() for x in values], 'seed': out.grad.detach().clone(),
                          'expected': flash.detach().clone(), 'gradients': flash_grads,
                          'math_expected': math.detach().clone(), 'math_gradients': math_grads})
            records.append({'fixture': fixture, 'site': f'block_{i}.sdpa', 'math_vs_flash_nrmse':
                {name: ((a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-12)).item()
                 for name, a, b in zip(['forward', 'q', 'k', 'v'], [math, *math_grads], [flash, *flash_grads])}})
        del norms, model, recorder, prediction, loss
    output = Path('outputs/tenstorrent/backward_sites')
    output.mkdir(exist_ok=True)
    torch.save(sites, output / 'sites.pt')
    report = {'npu_executions': 0, 'checkpoint_revision': metadata['revision'], 'sites': records}
    (output / 'capture.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
