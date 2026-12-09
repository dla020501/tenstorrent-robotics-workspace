"""CPU-only diagnosis of saved full-model BF16 native gradient evidence.

No TTNN/TTML imports. A matching upstream seed tests the state adaptor VJP
independently of upstream error. FP32 probes use identical quantized input
values/weights/targets to measure internal BF16 numerical sensitivity.
"""
import json
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from models.rdt_runner import RDTRunner


def main():
    torch.set_num_threads(4)
    root = Path('outputs/tenstorrent/fm_device')
    output_root = root / 'direct_sfpu_attention'
    inputs = torch.load(root / 'cpu_evidence.pt', weights_only=True, map_location='cpu')
    observed = torch.load(output_root / 'device_evidence.pt', weights_only=True, map_location='cpu')
    gradients = torch.load(output_root / 'gradients.pt', weights_only=True, mmap=True, map_location='cpu')
    gradients['expected'] = torch.load(root / 'gradients.pt', weights_only=True, mmap=True, map_location='cpu')['expected']
    source = Path('outputs/tenstorrent/checkpoint')
    cfg = json.loads((source / 'source.json').read_text())['config']
    checkpoint = torch.load((source / 'weights_path.txt').read_text(), weights_only=True,
                             mmap=True, map_location='cpu')
    adaptor = nn.Sequential(nn.Linear(20, 1024), nn.SiLU(), nn.Linear(1024, 1024),
                            nn.SiLU(), nn.Linear(1024, 1024)).to(torch.bfloat16)
    adaptor.load_state_dict({name.removeprefix('state_adaptor.'): value for name, value in checkpoint.items()
                             if name.startswith('state_adaptor.')})
    result = {'npu_executions': 0, 'state_adaptor_seed_replay': {}, 'fp32_probes': {}}
    for label in ['expected', 'actual']:
        adaptor.zero_grad(set_to_none=True)
        output = adaptor(inputs['state'])
        seed = gradients[label]['state_adaptor.4.bias'].to(torch.bfloat16).reshape_as(output)
        output.backward(seed)
        result['state_adaptor_seed_replay'][label] = {
            'state_adaptor.' + name: ((gradients['actual']['state_adaptor.' + name] - value.grad.float()).norm()
                                     / value.grad.float().norm()).item()
            for name, value in adaptor.named_parameters()}

    config = {name: cfg[name] for name in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']}
    model = RDTRunner(cfg['action_dim'], cfg['pred_horizon'], config, cfg['act_pos_emb_config'],
                      state_dim=cfg['state_dim'], dtype=torch.float32)
    model.load_state_dict({name: value.float() for name, value in checkpoint.items()}, strict=True, assign=True)
    selected = []
    for name, param in model.named_parameters():
        needed = name.startswith('state_adaptor.') or name in [
            'model.state_pos_emb', 'model.t_embedder.mlp.2.bias',
            'model.blocks.0.attn.wq.weight', 'model.final_layer.ffn.fc2.weight']
        param.requires_grad_(needed)
        if needed:
            selected.append((name, param))
    time = inputs['timestep'].reshape(1, 1, 1)
    noisy = (inputs['actions'] * time + inputs['noise'] * (1 - time)).to(torch.bfloat16).float()
    cache = [tuple(value.float() for value in pair) for pair in inputs['cache']]
    with sdpa_kernel(SDPBackend.MATH):
        prediction = model.predict_velocity(None, cache, inputs['mask'], None,
                                             inputs['state'].float(), noisy, inputs['timestep'])
    target = (inputs['actions'] - inputs['noise']).float()
    loss = torch.nn.functional.mse_loss(prediction, target)
    fp32 = torch.autograd.grad(loss, [param for _, param in selected])
    for (name, _), reference in zip(selected, fp32):
        result['fp32_probes'][name] = {
            label + '_BF16_vs_FP32': ((gradients[label][name].float() - reference).norm()
                                      / reference.norm()).item() for label in ['expected', 'actual']}
    native_target = observed['actual_trace']['loss_target'].reshape_as(target)
    oracle = torch.nn.functional.mse_loss(observed['actual_forward'], native_target)
    result['loss_internal_absolute_error'] = (observed['actual_loss'] - oracle).abs().item()
    result['target_rounding'] = {'differing_elements': (native_target != target).sum().item(),
                                  'maximum_absolute_difference': (native_target - target).abs().max().item()}
    torch.testing.assert_close(observed['actual_loss'], oracle, atol=1e-6, rtol=1e-5)
    result['state_adaptor_same_seed_passed'] = all(error <= 0.001
        for error in result['state_adaptor_seed_replay']['actual'].values())
    torch.save({name: value for (name, _), value in zip(selected, fp32)}, output_root / 'fp32_probe_gradients.pt')
    (output_root / 'backward_diagnostic.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    assert result['state_adaptor_same_seed_passed']


if __name__ == '__main__':
    main()
