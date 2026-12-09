"""Recover the successful CPU training inputs and audit its actual precision.

The historical run remains immutable. Noise and sample order are verified
against its first loss and final saved RNG state before any NPU comparison.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
from pathlib import Path

import torch
from models.rdt_runner import RDTRunner
from tenstorrent.shard_data import RobotShardStream


def record_dtype(module, inputs, output):
    module.audit_rows.append({'module': module.audit_name,
        'inputs': [str(value.dtype) for value in inputs if isinstance(value, torch.Tensor)],
        'output': str(output.dtype) if isinstance(output, torch.Tensor) else None})


def main():
    assert torch.__version__ == '2.7.1+cpu'
    torch.set_num_threads(16)
    torch.set_num_interop_threads(1)
    prior = Path('/data/s2/minseok/rdt2-assets/evidence/cpu_reactive_teacher_20261108')
    root = prior.parent / 'matched_reactive_training_20261116'
    root.mkdir(exist_ok=True)
    assert not (root / 'cpu_first_step.pt').exists()
    config = json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    initial = Path(Path('outputs/tenstorrent/checkpoint/weights_path.txt').read_text().strip())
    records = torch.load(prior / 'corrected_cpu_features.pt', weights_only=True, mmap=True)
    dataset = prior / 'sim_dataset'
    sampler = RobotShardStream([dataset / 'train/shards/shard-000000.tar'],
                               dataset / 'instructions.json', seed=2026110835)
    torch.manual_seed(2026110836)
    expert = RDTRunner(config['action_dim'], config['pred_horizon'],
        {key: config[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']},
        config['act_pos_emb_config'], state_dim=config['state_dim'], dtype=torch.float32)
    expert.load_state_dict(torch.load(initial, weights_only=True, mmap=True, map_location='cpu'), strict=True)
    rng_start = torch.get_rng_state()
    order, noises, times = [], [], []
    for step in range(1000):
        order.append(sampler.indices(32))
        micro_noise, micro_time = [], []
        for _ in range(2):
            micro_noise.append(torch.randn((16, 24, 20)))
            micro_time.append(expert.sample_timesteps(16, torch.device('cpu')))
        noises.append(torch.cat(micro_noise)); times.append(torch.cat(micro_time))
        sampler.commit(32)
    historical = torch.load(prior / 'latest_training_checkpoint.pt', weights_only=True, mmap=True)
    rng_match = torch.equal(torch.get_rng_state(), historical['torch_rng'])
    report = {'scope': __doc__, 'historical_final_rng_matches': rng_match,
        'initial_weights_sha256': hashlib.file_digest(initial.open('rb'), 'sha256').hexdigest(),
        'dtype_trace': [], 'first_micro_losses': [], 'completed': False}
    (root / 'cpu_precision.json').write_text(json.dumps(report, indent=2)+'\n')
    assert rng_match, 'Do not call reconstructed randomness identical without verification'
    torch.save({'indices': torch.tensor(order), 'noise': torch.stack(noises), 'timestep': torch.stack(times),
                'rng_start': rng_start, 'rng_final': torch.get_rng_state()}, root / 'historical_training_inputs.pt')
    del historical
    hooks = []
    for name, module in expert.named_modules():
        if name.startswith(('state_adaptor', 'act_adaptor', 'model.t_embedder', 'model.blocks.0.', 'model.final_layer')):
            module.audit_rows = report['dtype_trace']; module.audit_name = name
            hooks.append(module.register_forward_hook(record_dtype))
    torch.set_rng_state(rng_start)
    optimizer = torch.optim.AdamW(expert.parameters(), lr=3e-7, betas=(.9,.999), eps=1e-8, weight_decay=.01)
    predictions = []
    for start in [0,16]:
        rows = [records['train'][index] for index in order[0][start:start+16]]
        inputs = {'lang_kv_cache': [tuple(torch.cat([row['cache'][layer][part] for row in rows])
            for part in range(2)) for layer in range(14)], 'lang_attn_mask': torch.cat([row['mask'] for row in rows]),
            'state_tokens': torch.cat([row['states'] for row in rows]),
            'action_gt': torch.cat([row['normalized'] for row in rows])}
        with torch.autocast('cpu', dtype=torch.bfloat16):
            loss = expert.compute_loss(**inputs)
        (loss/2).backward(); report['first_micro_losses'].append(float(loss.detach()))
        for hook in hooks: hook.remove()
        hooks.clear()
    expected_loss = json.loads((prior / 'training.json').read_text())['updates'][0]['flow_loss']
    report.update(first_loss=sum(report['first_micro_losses'])/2, historical_first_loss=expected_loss)
    report['first_loss_matches'] = report['first_loss'] == expected_loss
    (root / 'cpu_precision.json').write_text(json.dumps(report, indent=2)+'\n')
    assert report['first_loss_matches'], 'Stop before comparing a different historical sequence'
    gradients = {name: p.grad.clone() for name,p in expert.named_parameters() if p.grad is not None}
    assert len(gradients) == 250
    norm = torch.nn.utils.clip_grad_norm_(expert.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    torch.save({'gradients': gradients, 'after': expert.state_dict(), 'config': config,
                'initial_weights': str(initial)}, root / 'cpu_first_step.pt')
    report.update(completed=True, active_gradients=len(gradients), gradient_norm=float(norm))
    (root / 'cpu_precision.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key:value for key,value in report.items() if key!='dtype_trace'}, indent=2), flush=True)


if __name__ == '__main__': main()
