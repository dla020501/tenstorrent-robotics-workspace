"""CPU-only replay of condition-branch gradients from full-model evidence."""
import json
from pathlib import Path

import torch
from torch import nn

from models.rdt_runner import RDTRunner


def capture_partial(module, grad_input, grad_output):
    module.condition_gradient = grad_input[0].detach()


def capture_condition(module, inputs):
    module.condition = inputs[1].detach()


def main():
    torch.set_num_threads(4)
    root = Path('outputs/tenstorrent/fm_device')
    e = torch.load(root / 'cpu_evidence.pt', weights_only=True, map_location='cpu')
    n = torch.load(root / 'device_evidence.pt', weights_only=True, map_location='cpu')
    g = torch.load(root / 'gradients.pt', weights_only=True, map_location='cpu')
    source = Path('outputs/tenstorrent/checkpoint')
    cfg = json.loads((source / 'source.json').read_text())['config']
    weights = torch.load((source / 'weights_path.txt').read_text(), weights_only=True, mmap=True, map_location='cpu')
    m = RDTRunner(cfg['action_dim'], cfg['pred_horizon'],
                  {key: cfg[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']},
                  cfg['act_pos_emb_config'], state_dim=cfg['state_dim'], dtype=torch.bfloat16)
    m.load_state_dict(weights, strict=True, assign=True)
    for name, value in m.named_parameters():
        value.requires_grad_(name == 'model.state_pos_emb')
    modules = [block.adaLN_modulation[0] for block in m.model.blocks] + [m.model.final_layer.adaLN_modulation[0]]
    for module in modules:
        module.register_full_backward_hook(capture_partial)
    m.model.blocks[0].register_forward_pre_hook(capture_condition)
    t = e['timestep'].reshape(1, 1, 1)
    noisy = (e['actions'] * t + e['noise'] * (1 - t)).to(torch.bfloat16)
    pred = m.predict_velocity(None, e['cache'], e['mask'], None, e['state'], noisy, e['timestep'])
    torch.nn.functional.mse_loss(pred.float(), (e['actions'] - e['noise']).float()).backward()
    condition = n['actual_trace']['timestep_condition'].reshape(1, -1).to(torch.bfloat16)
    prefixes = [f'model.blocks.{i}' for i in range(cfg['rdt']['depth'])] + ['model.final_layer']
    native_partials = []
    for prefix in prefixes:
        grad = g['actual'][prefix + '.adaLN_modulation.1.bias'].to(torch.bfloat16).reshape(1, -1)
        weight = weights[prefix + '.adaLN_modulation.1.weight'].to(torch.bfloat16)
        d_activation = grad @ weight
        x = condition.detach().requires_grad_()
        precise, = torch.autograd.grad(torch.nn.functional.silu(x), x, d_activation)
        native_partials.append(precise)
    cpu_sum = torch.cat([g['expected']['model.t_embedder.mlp.2.bias'].reshape(1, -1),
                         g['expected']['model.state_pos_emb'].reshape(1, -1)], dim=-1).float()
    native_sum = torch.cat([g['actual']['model.t_embedder.mlp.2.bias'].reshape(1, -1),
                            g['actual']['model.state_pos_emb'].reshape(1, -1)], dim=-1).float()
    variants = {'observed_native': native_sum}
    for label, partials in [('cpu_partial', [module.condition_gradient for module in modules]),
                            ('native_partial_precise_silu', native_partials)]:
        for order, sequence in [('ascending', partials), ('descending', list(reversed(partials)))]:
            total = sequence[0]
            for term in sequence[1:]:
                total = total + term
            variants[label + '_' + order] = total.float()
        variants[label + '_fp32_sum'] = torch.stack([value.float() for value in partials]).sum(0)
    adaptor = nn.Sequential(nn.Linear(20, 1024), nn.SiLU(), nn.Linear(1024, 1024),
                            nn.SiLU(), nn.Linear(1024, 1024)).to(torch.bfloat16)
    adaptor.load_state_dict({name.removeprefix('state_adaptor.'): value for name, value in weights.items()
                             if name.startswith('state_adaptor.')})
    result = {'npu_executions': 0, 'variants': {}}
    for label, total in variants.items():
        adaptor.zero_grad(set_to_none=True)
        adaptor(e['state']).backward(total[:, 1024:].to(torch.bfloat16).reshape(1, 1, 1024))
        result['variants'][label] = {
            'condition_nrmse_vs_cpu': ((total - cpu_sum).norm() / cpu_sum.norm()).item(),
            'condition_nrmse_vs_native': ((total - native_sum).norm() / native_sum.norm()).item(),
            'state_parameter_nrmse': {
                'state_adaptor.' + name: ((param.grad.float() - g['expected']['state_adaptor.' + name].float()).norm()
                                         / g['expected']['state_adaptor.' + name].float().norm()).item()
                for name, param in adaptor.named_parameters()}}
    (root / 'condition_accumulation_diagnostic.json').write_text(json.dumps(result, indent=2))
    torch.save({'cpu': [module.condition_gradient for module in modules],
                'native_precise_silu': native_partials, 'cpu_condition': m.model.blocks[0].condition,
                'native_condition': condition}, root / 'condition_partials.pt')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
