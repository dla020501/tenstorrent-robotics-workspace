"""CPU-only contract check. Never imports a TT backend or opens an NPU."""
import copy
import io
import json
from pathlib import Path

import torch
import yaml

from models.rdt.attention import CrossAttention
from models.rdt.model import RDT
from models.rdt_runner import RDTRunner
from tenstorrent.flow_matching import FlowMatchingStep


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261103)
    config = yaml.safe_load(Path('configs/rdt/post_train.yaml').read_text())
    # Inspect the full production expert without allocating weights or devices.
    common = config['common']
    production = config['model']['rdt']
    with torch.device('meta'):
        full = RDT(common['action_chunk_size'], common['action_dim'], production,
                   [('action', common['action_chunk_size']), ('register', production['num_register_tokens'])],
                   None, 16, None, 0, dtype=torch.bfloat16)
    production_params = sum(p.numel() for p in full.parameters())

    small = {**config['model'], 'rdt': {**production, 'hidden_size': 128,
             'depth': 2, 'num_heads': 2, 'num_kv_heads': 1, 'multiple_of': 32}}
    runner = RDTRunner(common['action_dim'], common['action_chunk_size'], small,
                       [('action', common['action_chunk_size']), ('register', 4)],
                       max_lang_len=16, state_dim=common['state_dim'], dtype=torch.float32)
    # Fresh upstream initialization zeros output and gates, hiding interior
    # backward failures. Nonzero deterministic weights exercise every block.
    with torch.no_grad():
        for name, parameter in runner.named_parameters():
            if 'adaLN_modulation' in name or 'final_layer.ffn.fc2' in name:
                parameter.normal_(std=0.02)
    state = torch.randn(1, 1, 20)
    actions, noise = torch.randn(1, 24, 20), torch.randn(1, 24, 20)
    time = torch.tensor([0.37])
    language = torch.randn(1, 16, 128)
    mask = torch.arange(16).reshape(1, 16) < 12

    # Explicit attention (needed for custom fused lowering) must agree with
    # upstream SDPA, including padded condition tokens and all gradients.
    sdpa = CrossAttention(small['rdt'])
    explicit = copy.deepcopy(sdpa)
    explicit.use_flash_attn = False
    x = torch.randn(1, 28, 128, requires_grad=True)
    c = language.clone().requires_grad_()
    expected = sdpa(x, c=c, mask=mask)
    actual = explicit(x, c=c, mask=mask)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    expected_grads = torch.autograd.grad(expected.square().sum(), (x, c, *sdpa.parameters()))
    actual_grads = torch.autograd.grad(actual.square().sum(), (x, c, *explicit.parameters()))
    for a, b in zip(actual_grads, expected_grads):
        torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-4)

    step = FlowMatchingStep(runner)
    inputs = (state, actions, noise, time, language, mask)
    noisy = actions * time.reshape(-1, 1, 1) + noise * (1 - time.reshape(-1, 1, 1))
    velocity = runner.predict_velocity(language, None, mask, None, state, noisy, time)
    loss = step(*inputs)
    torch.testing.assert_close(loss, torch.nn.functional.mse_loss(velocity, actions - noise))

    # Export the real module's fixed-shape graph; no hardware/compiler claim.
    exported = torch.export.export(step, inputs, strict=True)
    torch.testing.assert_close(exported.module()(*inputs), loss)
    optimizer = torch.optim.AdamW(step.parameters(), lr=1e-4)
    before = {name: p.detach().clone() for name, p in runner.named_parameters()}
    losses = []
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        value = step(*inputs)
        assert torch.isfinite(value)
        value.backward()
        for name, parameter in runner.named_parameters():
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
        optimizer.step()
        losses.append(value.item())
    changed = [n for n, p in runner.named_parameters() if not torch.equal(p, before[n])]
    assert len(changed) == len(before), set(before) - set(changed)
    assert losses[-1] < losses[0], losses
    assert len(optimizer.state) == len(before)
    checkpoint = io.BytesIO()
    torch.save({'model': runner.state_dict(), 'optimizer': optimizer.state_dict()}, checkpoint)
    checkpoint.seek(0)
    saved = torch.load(checkpoint, weights_only=True)
    restored = copy.deepcopy(runner)
    restored.load_state_dict(saved['model'], strict=True)
    resumed_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-4)
    resumed_optimizer.load_state_dict(saved['optimizer'])
    for p, q in zip(runner.parameters(), restored.parameters()):
        torch.testing.assert_close(p, q, atol=0, rtol=0)
    for model, opt in ((step, optimizer), (FlowMatchingStep(restored), resumed_optimizer)):
        opt.zero_grad(set_to_none=True)
        model(*inputs).backward()
        opt.step()
    for p, q in zip(runner.parameters(), restored.parameters()):
        torch.testing.assert_close(p, q, atol=0, rtol=0)

    # Exercise Qwen's precomputed K/V conditioning interface used in production.
    cache = [(torch.randn(1, 1, 16, 64), torch.randn(1, 1, 16, 64)) for _ in range(2)]
    cached = runner.predict_velocity(None, cache, mask, None, state, noisy, time)
    cached.square().mean().backward()
    assert cached.shape == actions.shape and torch.isfinite(cached).all()
    prediction = runner.predict_action(lang_tokens=language, lang_attn_mask=mask,
                                       state_tokens=state, noisy_action=noise.clone())
    assert prediction.shape == actions.shape and torch.isfinite(prediction).all()
    output = Path('outputs/tenstorrent/cpu_contract')
    output.mkdir(parents=True, exist_ok=True)
    torch.export.save(exported, output / 'flow_matching.pt2')
    summary = {'npu_executions': 0, 'scope': 'CPU fixture, original RDT2 classes; not a completed hardware port',
               'production_expert_parameters': production_params, 'production_config': production,
               'fixture_config': small['rdt'], 'losses': losses, 'updated_parameters': len(changed),
               'optimizer_states': len(optimizer.state), 'cross_attention_mask_forward_backward': 'passed',
               'kv_conditioning': 'passed', 'euler_inference_steps': runner.num_inference_timesteps,
               'checkpoint_model_restore': 'passed', 'optimizer_state_loaded': True,
               'resumed_update_exact_match': True,
               'exported_ops': sorted({str(node.target) for node in exported.graph.nodes if node.op == 'call_function'})}
    (output / 'result.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
