"""Real-data FM expert loss/VJP/AdamW on NPU 5, with recorded CPU Qwen KV.

Native vision/language and native RVQ are explicitly outside this check.
Retains the existing full-model nonzero-gradient thresholds; a zero oracle
gradient requires exact zero, since cosine similarity is undefined there.
"""
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
from torch.nn.attention import SDPBackend, sdpa_kernel
from models.rdt_runner import RDTRunner
from tenstorrent.checkpoint_layout import from_ttml_layout
from tenstorrent.ttml_fm import TTMLFMExpert
from tenstorrent.verify_fm_device import make_native_fixture, device_handles


def main():
    torch.set_num_threads(4)
    root = Path('outputs/tenstorrent/real_fixture')
    e = torch.load(root / 'fm_inputs.pt', weights_only=True, map_location='cpu')
    source = Path('outputs/tenstorrent/checkpoint')
    cfg = json.loads((source / 'source.json').read_text())['config']
    weights = torch.load((source / 'weights_path.txt').read_text(), weights_only=True, mmap=True, map_location='cpu')
    cpu = RDTRunner(cfg['action_dim'], cfg['pred_horizon'],
        {key: cfg[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']},
        cfg['act_pos_emb_config'], state_dim=cfg['state_dim'], dtype=torch.bfloat16)
    cpu.load_state_dict({name: value.to(torch.bfloat16) for name, value in weights.items()}, strict=True, assign=True)
    t = e['timestep'].reshape(1, 1, 1)
    noisy = (e['actions'] * t + e['noise'] * (1-t)).to(torch.bfloat16)
    expected = cpu.predict_velocity(None, e['cache'], e['mask'], None, e['state'], noisy, e['timestep'])
    expected_loss = torch.nn.functional.mse_loss(expected.float(), (e['actions'] - e['noise']).float())
    expected_loss.backward()
    expected_grads = {name: p.grad for name, p in cpu.named_parameters() if p.grad is not None}
    assert len(expected_grads) == 250
    cpu.zero_grad(set_to_none=True)
    with sdpa_kernel(SDPBackend.MATH):
        math_forward = cpu.predict_velocity(None, e['cache'], e['mask'], None, e['state'], noisy, e['timestep'])
        math_loss = torch.nn.functional.mse_loss(math_forward.float(), (e['actions']-e['noise']).float())
        math_loss.backward()
    math_grads = {name: p.grad for name, p in cpu.named_parameters() if p.grad is not None}
    report = {'passed': False, 'pid': os.getpid(), 'restricted_pci_device': 5,
              'scope': 'Real robot FM expert training with recorded CPU RDT2-VQ conditioning; no native Qwen/RVQ claim',
              'sample_key': e['sample_key'], 'conditioning_revision': e['conditioning_revision'],
              'condition_tokens': e['mask'].shape[-1], 'cpu_loss': expected_loss.item(),
              'self_attention_backend': 'native FP32 SFPU mathematical SDPA',
              'math_cpu_loss': math_loss.item(),
              'math_thresholds': {'gradient_nrmse': 0.01, 'gradient_cosine': 0.9999, 'forward_nrmse': 0.01},
              'thresholds': {'forward_atol': 0.04, 'forward_rtol': 0.04, 'forward_nrmse': 0.03,
                             'gradient_nrmse': 0.08, 'gradient_cosine': 0.995, 'zero_gradient': 'exact zero'},
              'source_sha256': {name: hashlib.sha256(Path('tenstorrent', name).read_bytes()).hexdigest()
                                for name in ['ttml_fm.py', 'ttml_ops.py', 'ttml_attention.py', 'ttml_linear.py']},
              'direct_linear_source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [Path('tenstorrent/sfpu_linear.py'), *sorted(Path('tenstorrent/kernels').glob('sfpu_linear_*.cpp'))]}}
    output = Path('outputs/tenstorrent/real_fm_direct_attention')
    output.mkdir(exist_ok=True)
    (output / 'result.json').write_text(json.dumps(report, indent=2))
    assert not device_handles(), device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1, 1], [0])
    try:
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5]
        model = TTMLFMExpert(cfg, weights)
        inputs, timestep, cache, mask = make_native_fixture(e, cfg, context.get_device(), model.padded_tokens)
        loss = model.loss(*inputs, timestep, cache, mask)
        observed = torch.from_numpy(model.trace['prediction'].to_numpy(ttnn.float32)).reshape_as(expected)
        report['device_loss'] = float(loss.to_numpy(ttnn.float32).reshape(-1)[0])
        report['forward_nrmse'] = ((observed - expected.float()).norm() / expected.float().norm()).item()
        report['math_forward_nrmse'] = ((observed-math_forward.float()).norm()/math_forward.float().norm()).item()
        target = (e['actions'] - e['noise']).float()
        native_target = torch.from_numpy(model.trace['loss_target'].to_numpy(ttnn.float32)).reshape_as(target)
        assert torch.equal(native_target, target)
        oracle_loss = torch.nn.functional.mse_loss(observed, target)
        torch.testing.assert_close(torch.tensor(report['device_loss']), oracle_loss, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(torch.tensor(report['device_loss']), expected_loss.detach(), atol=0.02, rtol=0.02)
        torch.testing.assert_close(observed, expected.float(), atol=0.04, rtol=0.04)
        assert report['forward_nrmse'] <= 0.03
        loss.backward(False)
        assert {name for name, p in model.parameters.items() if p.is_grad_initialized()} == set(expected_grads)
        gradients, report['gradient_errors'], report['math_gradient_errors'] = {}, {}, {}
        for name, ref in expected_grads.items():
            raw = ttnn.to_torch(model.parameters[name].get_grad()).float()
            value = from_ttml_layout(name, raw, model.original_shapes[name], model.kv_heads, model.head_dim)
            gradients[name] = value.to(torch.bfloat16)
            ref = ref.float()
            error = ((value-ref).norm() / ref.norm().clamp_min(1e-12)).item()
            cosine = (float(torch.count_nonzero(value) == 0) if torch.count_nonzero(ref) == 0 else
                      torch.nn.functional.cosine_similarity(value.flatten(), ref.flatten(), dim=0).item())
            report['gradient_errors'][name] = {'nrmse': error, 'cosine': cosine}
            ref_math = math_grads[name].float()
            error = ((value-ref_math).norm()/ref_math.norm().clamp_min(1e-12)).item()
            cosine = (float(torch.count_nonzero(value) == 0) if torch.count_nonzero(ref_math) == 0 else
                      torch.nn.functional.cosine_similarity(value.flatten(), ref_math.flatten(), dim=0).item())
            report['math_gradient_errors'][name] = {'nrmse': error, 'cosine': cosine}
        report['gradient_gate_failures'] = [name for name, err in report['gradient_errors'].items()
             if not math.isfinite(err['nrmse']) or err['nrmse'] > 0.08 or err['cosine'] < 0.995]
        report['gradient_gate_passed'] = not report['gradient_gate_failures']
        report['math_gradient_gate_failures'] = [name for name, err in report['math_gradient_errors'].items()
             if not math.isfinite(err['nrmse']) or err['nrmse'] > 0.01 or err['cosine'] < 0.9999]
        report['math_gate_passed'] = not report['math_gradient_gate_failures'] and report['math_forward_nrmse'] <= 0.01
        evidence_path = Path('/data/s2/minseok/rdt2-assets/evidence/real_fm_direct_attention')
        evidence_path.mkdir(parents=True, exist_ok=True)
        torch.save({'actual': gradients, 'expected': expected_grads, 'actual_forward': observed,
                    'expected_forward': expected.detach(), 'math_expected': math_grads,
                    'math_expected_forward': math_forward.detach()}, evidence_path / 'gradients.pt')
        report['evidence_path'] = str(evidence_path / 'gradients.pt')
        context.reset_graph()
        trainable = ttml.NamedParameters()
        for name in expected_grads:
            trainable[name] = model.parameters[name]
        config = ttml.optimizers.AdamWFullPrecisionConfig.make(lr=1e-5, beta1=0.9, beta2=0.999,
                                                              epsilon=1e-8, weight_decay=0.01)
        optimizer = ttml.optimizers.AdamWFullPrecision(trainable, config)
        references = {name: torch.nn.Parameter(weights[name].to(torch.bfloat16).float()) for name in expected_grads}
        cpu_optimizer = torch.optim.AdamW(list(references.values()), lr=1e-5, betas=(0.9,0.999),
                                          eps=1e-8, weight_decay=0.01, foreach=False)
        for name, p in references.items():
            p.grad = gradients[name].float()
        cpu_optimizer.step()
        optimizer.step()
        state = optimizer.get_state_dict()
        assert state['steps'] == 1 and len(state['master_weights']) == 250
        report['optimizer_max_abs'] = {'master_weights': 0.0, 'exp_avg': 0.0, 'exp_avg_sq': 0.0, 'visible': 0.0}
        for name, ref in references.items():
            expected_states = {'master_weights': ref.detach(), **cpu_optimizer.state[ref]}
            for field in ['master_weights', 'exp_avg', 'exp_avg_sq']:
                raw = torch.from_numpy(state[field][name].to_numpy(ttnn.float32))
                value = from_ttml_layout(name, raw, model.original_shapes[name], model.kv_heads, model.head_dim)
                report['optimizer_max_abs'][field] = max(report['optimizer_max_abs'][field], (value-expected_states[field]).abs().max().item())
                torch.testing.assert_close(value, expected_states[field], atol=2e-7 if field == 'master_weights' else 2e-6, rtol=2e-4)
                if field == 'master_weights':
                    rounded = value.to(torch.bfloat16).float()
            raw = torch.from_numpy(model.parameters[name].to_numpy(ttnn.float32, precision=ttml.autograd.PreferredPrecision.NATIVE))
            value = from_ttml_layout(name, raw, model.original_shapes[name], model.kv_heads, model.head_dim)
            torch.testing.assert_close(value, rounded, atol=0.0, rtol=0.0)
        report['optimizer_gate_passed'] = True
        report['passed'] = report['gradient_gate_passed']
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic() - start
        (output / 'result.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ['gradient_errors','math_gradient_errors']}, indent=2))
    assert report['passed'], report['gradient_gate_failures']


if __name__ == '__main__':
    main()
