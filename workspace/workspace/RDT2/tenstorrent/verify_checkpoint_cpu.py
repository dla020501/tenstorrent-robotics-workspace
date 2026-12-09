"""Actual pinned RDT2-FM checkpoint: full-size CPU forward/backward/update.

Conditioning and actions are synthetic; this is architecture/training-path
qualification, not robot-task evaluation or an NPU training result.
"""
import json
import time
from pathlib import Path

import torch

from models.rdt_runner import RDTRunner
from tenstorrent.checkpoint_layout import verify_layouts


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261103)
    root = Path('outputs/tenstorrent/checkpoint')
    source = json.loads((root / 'source.json').read_text())
    cfg = source['config']
    checkpoint = torch.load((root / 'weights_path.txt').read_text(), map_location='cpu', weights_only=True, mmap=True)
    assert isinstance(checkpoint, dict)
    layouts = verify_layouts(checkpoint, cfg)
    model_config = {key: cfg[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']}
    runner = RDTRunner(cfg['action_dim'], cfg['pred_horizon'], model_config,
                       cfg['act_pos_emb_config'], state_dim=cfg['state_dim'], dtype=torch.float32)
    runner.load_state_dict({name: value.float() for name, value in checkpoint.items()}, strict=True, assign=True)
    assert all(p.device.type == 'cpu' and p.dtype == torch.float32 for p in runner.parameters())
    width = cfg['rdt']['hidden_size']
    heads = cfg['rdt']['num_heads']
    kv_heads = cfg['rdt']['num_kv_heads']
    depth = cfg['rdt']['depth']
    cache = [(torch.randn(1, kv_heads, 16, width // heads),
              torch.randn(1, kv_heads, 16, width // heads)) for _ in range(depth)]
    state = torch.randn(1, 1, cfg['state_dim'])
    actions = torch.randn(1, cfg['pred_horizon'], cfg['action_dim'])
    noise = torch.randn_like(actions)
    t = torch.tensor([0.37])
    noisy = actions * t.reshape(1, 1, 1) + noise * (1 - t.reshape(1, 1, 1))
    mask = torch.arange(16).reshape(1, 16) < 12
    start = time.monotonic()
    velocity = runner.predict_velocity(None, cache, mask, None, state, noisy, t)
    assert velocity.shape == actions.shape and torch.isfinite(velocity).all()
    loss = torch.nn.functional.mse_loss(velocity, actions - noise)
    loss.backward()
    # In the actual cached-Qwen path, these condition-projection parameters
    # are intentionally bypassed, unlike the direct language-token fixture.
    unused = [name for name, p in runner.named_parameters() if p.grad is None]
    expected_unused = {f'model.blocks.{i}.{suffix}' for i in range(depth)
                       for suffix in ['cond_norm.weight', 'cross_attn.wkv.weight', 'cross_attn.norm_k.weight']}
    assert set(unused) == expected_unused, unused
    for name, p in runner.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name
    tracked = ['model.blocks.0.attn.wq.weight', 'model.final_layer.ffn.fc2.weight']
    before = {name: p.detach().clone() for name, p in runner.named_parameters() if name in tracked}
    optimizer = torch.optim.AdamW(runner.parameters(), lr=1e-5)
    optimizer.step()
    changed = {name: not torch.equal(p, before[name]) for name, p in runner.named_parameters() if name in tracked}
    assert all(changed.values()), changed
    assert len(optimizer.state) == len(list(runner.parameters())) - len(unused)
    result = {'repo_id': source['repo_id'], 'revision': source['revision'],
              'checkpoint_loaded_strictly': True, 'checkpoint_layout': layouts, 'parameters': sum(p.numel() for p in runner.parameters()),
              'parameter_tensors': len(list(runner.parameters())), 'forward_shape': list(velocity.shape),
              'loss': loss.item(), 'unused_cached_condition_parameters': unused,
              'optimizer_state_count': len(optimizer.state), 'updated_parameter_probes': changed,
              'seconds_forward_backward_update': time.monotonic() - start,
              'device': 'cpu', 'dtype': 'float32', 'npu_executions': 0,
              'scope': 'Full pretrained FM expert with synthetic Qwen KV/state/actions; not task-quality evaluation'}
    (root / 'cpu_result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
