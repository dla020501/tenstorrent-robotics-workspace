"""One bounded pretrained FM forward/backward/update check, only on NPU 5.

Qwen KV and robot inputs are synthetic. CPU PyTorch is an oracle, not a
fallback in the native graph. This does not qualify Qwen or task quality.
"""
import faulthandler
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
import ttml.checkpointing as checkpointing

from models.rdt_runner import RDTRunner
from tenstorrent.checkpoint_layout import from_ttml_layout
from tenstorrent.ttml_fm import TTMLFMExpert
from tenstorrent.verify_fusion_device import device_handles


def capture_block(module, inputs, output):
    module.cpu_observed = output.detach()


def make_native_fixture(evidence, config, device, tokens):
    inputs = [ttml.autograd.Tensor.from_numpy(value.float().reshape(shape).numpy(),
              ttnn.TILE_LAYOUT, ttnn.bfloat16) for value, shape in [
        (evidence['state'], (1, 1, 1, config['state_dim'])),
        (evidence['actions'], (1, 1, config['pred_horizon'], config['action_dim'])),
        (evidence['noise'], (1, 1, config['pred_horizon'], config['action_dim']))]]
    native_time = ttnn.from_torch(evidence['timestep'].reshape(1, 1, 1, 1), dtype=ttnn.float32,
                                 layout=ttnn.TILE_LAYOUT, device=device)
    length = evidence['cache'][0][0].shape[-2]
    padded_length = 32 * math.ceil(length / 32)
    cache = [tuple(ttml.autograd.Tensor.from_numpy(
        torch.nn.functional.pad(value.float(), (0, 0, 0, padded_length - length)).numpy(),
        ttnn.TILE_LAYOUT, ttnn.bfloat16) for value in pair) for pair in evidence['cache']]
    mask = torch.nn.functional.pad(evidence['mask'].float(), (0, padded_length - length))
    mask = mask.reshape(1, 1, 1, padded_length).expand(1, 1, tokens, padded_length).contiguous()
    native_mask = ttml.autograd.Tensor.from_numpy(mask.numpy(), ttnn.TILE_LAYOUT, ttnn.bfloat16)
    return inputs, native_time, cache, native_mask


def fingerprint_training_state(parameters, optimizer):
    groups = {'model': parameters}
    scalars = {}
    for name, value in optimizer.get_state_dict().items():
        if isinstance(value, ttml.NamedParameters):
            groups['optimizer.' + name] = value
        else:
            scalars[name] = value
    result = {'optimizer_scalars': scalars, 'tensors': {}}
    for group, values in groups.items():
        for name, value in values.items():
            native = value.get_value(ttml.autograd.PreferredPrecision.NATIVE)
            array = value.to_numpy(ttnn.float32, precision=ttml.autograd.PreferredPrecision.NATIVE)
            result['tensors'][group + ':' + name] = {'shape': list(native.shape), 'dtype': str(native.dtype),
                'sha256': hashlib.sha256(array.tobytes()).hexdigest()}
    return result


def main():
    faulthandler.enable()
    torch.set_num_threads(4)
    torch.manual_seed(20261103)
    root = Path('outputs/tenstorrent/checkpoint')
    output = Path('/data/s2/minseok/rdt2-assets/evidence/fm_resident_expert_training')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'device_evidence.pt').unlink(missing_ok=True)
    (output / 'gradients.pt').unlink(missing_ok=True)
    report = {'passed': False, 'pid': os.getpid(), 'stage': 'CPU preparation',
              'restricted_pci_device': 5, 'dtype': 'bfloat16', 'loss_dtype': 'float32',
              'scope': 'Full pretrained 14-block FM expert; synthetic Qwen KV, no Qwen execution',
              'thresholds': {'forward_atol': 0.04, 'forward_rtol': 0.04,
                             'forward_nrmse': 0.03, 'gradient_nrmse': 0.08,
                             'gradient_cosine': 0.995, 'loss_atol': 0.02, 'loss_rtol': 0.02}}
    report['sdk_patch_sha256'] = hashlib.sha256(
        Path('tenstorrent/patches/ttml_bf16_training_rounding.patch').read_bytes()).hexdigest()
    report['normalization'] = 'BF16 IO with fused FP32 intermediate forward/recomputed backward'
    report['normalization_program_sha256'] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(Path('outputs/tenstorrent/fusion_compile').glob('bf16_rms_*.json'))}
    report['activation_program_sha256'] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(Path('outputs/tenstorrent/fusion_compile').glob('bf16_silu_*.json'))}
    report['attention_program_sha256'] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(Path('outputs/tenstorrent/fusion_compile').glob('fp32_*.json'))}
    report['source_sha256'] = {name: hashlib.sha256(Path('tenstorrent', name).read_bytes()).hexdigest()
        for name in ['ttml_fm.py', 'ttml_ops.py', 'ttml_attention.py', 'ttml_linear.py','modulated_ffn.py','projected_attention.py','resident_block.py','resident_expert.py']}
    report['direct_linear_source_sha256'] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [Path('tenstorrent/sfpu_linear.py'), *sorted(Path('tenstorrent/kernels').glob('sfpu_linear_*.cpp'))]}
    report['persistent_ffn_source_sha256'] = {str(path):hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [Path('tenstorrent/persistent_ffn.py'),*sorted(Path('tenstorrent/kernels').glob('persistent_ffn*'))]}
    report['persistent_attention_source_sha256'] = {str(path):hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [Path('tenstorrent/persistent_attention.py'),*sorted(Path('tenstorrent/kernels').glob('persistent_attention*'))]}
    report['resident_program_source_sha256'] = {str(path):hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [Path('tenstorrent/resident_program.py'),*sorted(Path('tenstorrent/kernels').glob('resident_program*'))]}
    (output / 'attempt.json').write_text(json.dumps(report, indent=2))
    (output / 'result.json').write_text(json.dumps(report, indent=2))
    source = json.loads((root / 'source.json').read_text())
    cfg = source['config']
    checkpoint = torch.load((root / 'weights_path.txt').read_text(), weights_only=True, mmap=True, map_location='cpu')
    model_cfg = {key: cfg[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']}
    cpu = RDTRunner(cfg['action_dim'], cfg['pred_horizon'], model_cfg,
                    cfg['act_pos_emb_config'], state_dim=cfg['state_dim'], dtype=torch.bfloat16)
    cpu.load_state_dict({name: value.to(torch.bfloat16) for name, value in checkpoint.items()}, strict=True, assign=True)
    for block in cpu.model.blocks:
        block.register_forward_hook(capture_block)
    width = cfg['rdt']['hidden_size']
    head_dim = width // cfg['rdt']['num_heads']
    heads = cfg['rdt']['num_kv_heads']
    cache = [(torch.randn(1, heads, 16, head_dim).to(torch.bfloat16),
              torch.randn(1, heads, 16, head_dim).to(torch.bfloat16)) for _ in range(cfg['rdt']['depth'])]
    state = torch.randn(1, 1, cfg['state_dim']).to(torch.bfloat16)
    actions = torch.randn(1, cfg['pred_horizon'], cfg['action_dim']).to(torch.bfloat16)
    noise = torch.randn_like(actions)
    t = torch.tensor([0.375], dtype=torch.float32)
    noisy = (actions * t.reshape(1, 1, 1) + noise * (1 - t.reshape(1, 1, 1))).to(torch.bfloat16)
    mask = torch.arange(16).reshape(1, 16) < 12
    expected = cpu.predict_velocity(None, cache, mask, None, state, noisy, t)
    loss = torch.nn.functional.mse_loss(expected.float(), (actions - noise).float())
    loss.backward()
    expected_grads = {name: param.grad for name, param in cpu.named_parameters() if param.grad is not None}
    expected_unused = {f'model.blocks.{i}.{suffix}' for i in range(cfg['rdt']['depth'])
                       for suffix in ['cond_norm.weight', 'cross_attn.wkv.weight', 'cross_attn.norm_k.weight']}
    assert {name for name, param in cpu.named_parameters() if param.grad is None} == expected_unused
    report.update(checkpoint_revision=source['revision'], cpu_loss=loss.item(),
                  expected_gradient_tensors=len(expected_grads))
    reference_parameters = {name: torch.nn.Parameter(checkpoint[name].to(torch.bfloat16).float())
                             for name in expected_grads}
    reference_optimizer = torch.optim.AdamW(list(reference_parameters.values()), lr=1e-5,
        betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, foreach=False)
    cpu_evidence = {'expected_forward': expected.detach(), 'expected_loss': loss.detach(),
                    'state': state, 'actions': actions, 'noise': noise, 'timestep': t,
                    'cache': cache, 'mask': mask,
                    'expected_blocks': [block.cpu_observed for block in cpu.model.blocks]}
    torch.save(cpu_evidence, output / 'cpu_evidence.pt')
    assert not device_handles(), device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    report['stage'] = 'opening single device'
    (output / 'result.json').write_text(json.dumps(report, indent=2))
    context.open_device([1, 1], [0])
    try:
        device = context.get_device()
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5], report
        native = TTMLFMExpert(cfg, checkpoint)
        assert set(native.original_shapes) == set(cpu.state_dict())
        report['stage'] = 'full model forward'
        (output / 'result.json').write_text(json.dumps(report, indent=2))
        inputs, native_time, native_cache, native_mask = make_native_fixture(cpu_evidence, cfg, device, native.padded_tokens)
        native_loss = native.loss(*inputs, native_time, native_cache, native_mask)
        observed = torch.from_numpy(native.trace['prediction'].to_numpy(ttnn.float32)).reshape_as(expected)
        observed_loss = torch.from_numpy(native_loss.to_numpy(ttnn.float32)).reshape(())
        blocks = {name: torch.from_numpy(value.to_numpy(ttnn.float32)) for name, value in native.trace.items()}
        torch.save({'actual_forward': observed, 'actual_loss': observed_loss, 'actual_trace': blocks},
                   output / 'device_evidence.pt')
        report['forward_max_abs'] = (observed - expected.float()).abs().max().item()
        report['forward_nrmse'] = ((observed - expected.float()).norm() / expected.float().norm()).item()
        report['device_loss'] = observed_loss.item()
        loss_oracle = torch.nn.functional.mse_loss(observed, blocks['loss_target'].reshape_as(observed))
        report['loss_internal_absolute_error'] = (observed_loss - loss_oracle).abs().item()
        report['target_max_abs'] = (blocks['loss_target'].reshape_as(observed) - (actions - noise).float()).abs().max().item()
        report['block_nrmse'] = [((blocks[f'block_{i}'].reshape(1, native.padded_tokens, width)[:, :native.tokens]
                                  - ref.float()).norm() / ref.float().norm()).item()
                                 for i, ref in enumerate(cpu_evidence['expected_blocks'])]
        torch.testing.assert_close(observed, expected.float(), atol=0.04, rtol=0.04)
        assert report['forward_nrmse'] <= 0.03, report
        torch.testing.assert_close(observed_loss, loss.detach(), atol=0.02, rtol=0.02)
        torch.testing.assert_close(observed_loss, loss_oracle, atol=1e-6, rtol=1e-5)
        assert report['target_max_abs'] == 0.0, report['target_max_abs']
        report['stage'] = 'full model backward'
        (output / 'result.json').write_text(json.dumps(report, indent=2))
        native_loss.backward(False)
        actual_names = {name for name, param in native.parameters.items() if param.is_grad_initialized()}
        assert actual_names == set(expected_grads), (actual_names ^ set(expected_grads))
        report['gradient_errors'] = {}
        actual_gradients = {}
        for name in sorted(actual_names):
            grad = ttnn.to_torch(native.parameters[name].get_grad()).float()
            grad = from_ttml_layout(name, grad, native.original_shapes[name], native.kv_heads, native.head_dim)
            actual_gradients[name] = grad
            ref = expected_grads[name].float()
            nrmse = ((grad - ref).norm() / ref.norm().clamp_min(1e-12)).item()
            cosine = torch.nn.functional.cosine_similarity(grad.flatten(), ref.flatten(), dim=0).item()
            report['gradient_errors'][name] = {'nrmse': nrmse, 'cosine': cosine,
                                              'max_abs': (grad - ref).abs().max().item()}
        assert all(torch.equal(value, value.to(torch.bfloat16).float()) for value in actual_gradients.values())
        torch.save({'actual': {name: value.to(torch.bfloat16) for name, value in actual_gradients.items()},
                    'expected': expected_grads}, output / 'gradients.pt')
        (output / 'result.json').write_text(json.dumps(report, indent=2))
        report['gradient_gate_failures'] = [name for name, errors in report['gradient_errors'].items()
            if not math.isfinite(errors['nrmse']) or errors['nrmse'] > 0.08 or errors['cosine'] < 0.995]
        report['gradient_gate_passed'] = not report['gradient_gate_failures']
        # Keep the original numerical gate. Optimizer/checkpoint correctness
        # is an independent requirement tested with the actual native gradients;
        # passing it cannot turn a failed gradient comparison into an overall pass.
        context.reset_graph()
        report['stage'] = 'full model AdamW step'
        (output / 'result.json').write_text(json.dumps(report, indent=2))
        trainable = ttml.NamedParameters()
        for name in actual_names:
            trainable[name] = native.parameters[name]
        config = ttml.optimizers.AdamWFullPrecisionConfig.make(
            lr=1e-5, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01)
        optimizer = ttml.optimizers.AdamWFullPrecision(trainable, config)
        optimizer.step()
        state_dict = optimizer.get_state_dict()
        assert state_dict['steps'] == 1
        report['optimizer_updated_tensors'] = len(state_dict['master_weights'])
        assert report['optimizer_updated_tensors'] == len(expected_grads)
        for name, param in reference_parameters.items():
            param.grad = actual_gradients[name]
        reference_optimizer.step()
        report['optimizer_reference'] = 'PyTorch FP32 AdamW, identical BF16 initial values and actual native gradients'
        report['optimizer_errors'] = {}
        for name, param in reference_parameters.items():
            references = {'master_weights': param.detach(),
                          'exp_avg': reference_optimizer.state[param]['exp_avg'],
                          'exp_avg_sq': reference_optimizer.state[param]['exp_avg_sq']}
            report['optimizer_errors'][name] = {}
            for field, ref in references.items():
                raw = torch.from_numpy(state_dict[field][name].to_numpy(ttnn.float32))
                value = from_ttml_layout(name, raw, native.original_shapes[name], native.kv_heads, native.head_dim)
                report['optimizer_errors'][name][field] = (value - ref).abs().max().item()
                torch.testing.assert_close(value, ref, atol=2e-7 if field == 'master_weights' else 2e-6, rtol=2e-4)
                if field == 'master_weights':
                    master_value = value
            visible = torch.from_numpy(native.parameters[name].to_numpy(
                ttnn.float32, precision=ttml.autograd.PreferredPrecision.NATIVE))
            visible = from_ttml_layout(name, visible, native.original_shapes[name], native.kv_heads, native.head_dim)
            rounded = master_value.to(torch.bfloat16).float()
            report['optimizer_errors'][name]['visible_weights'] = (visible - rounded).abs().max().item()
            torch.testing.assert_close(visible, rounded, atol=0.0, rtol=0.0)
        report['optimizer_gate_passed'] = True
        del state_dict
        report['stage'] = 'saving full training checkpoint'
        report['resume_checkpoint_path'] = str(output/'step1.checkpoint')
        report['trainable_names'] = sorted(actual_names)
        (output / 'result.json').write_text(json.dumps(report, indent=2))
        checkpointing.save_checkpoint(report['resume_checkpoint_path'], model_params=native.parameters,
            optimizer=optimizer, header={'revision': source['revision'], 'step': 1})
        report['checkpoint_bytes'] = Path(report['resume_checkpoint_path']).stat().st_size
        report['stage'] = 'uninterrupted second training update'
        (output / 'result.json').write_text(json.dumps(report, indent=2))
        optimizer.zero_grad()
        context.reset_graph()
        second_loss = native.loss(*inputs, native_time, native_cache, native_mask)
        report['second_loss_uninterrupted'] = float(second_loss.to_numpy(ttnn.float32).reshape(-1)[0])
        second_loss.backward(False)
        optimizer.step()
        context.reset_graph()
        fingerprints = fingerprint_training_state(native.parameters, optimizer)
        (output / 'uninterrupted_state.json').write_text(json.dumps(fingerprints, indent=2))
        report['fingerprinted_tensors'] = len(fingerprints['tensors'])
        previous = output.parent/'fm_resident_block_stack_training'
        report['pre_expert_training_state_exact'] = fingerprints == json.loads((previous/'uninterrupted_state.json').read_text())
        baseline = json.loads((previous/'result.json').read_text())
        report['pre_expert_losses_exact'] = (report['device_loss']==baseline['device_loss'] and
            report['second_loss_uninterrupted']==baseline['second_loss_uninterrupted'])
        assert report['pre_expert_training_state_exact'] and report['pre_expert_losses_exact']
        report['execution_completed'] = True
        report['stage'] = 'waiting for fresh-process checkpoint resume verification'
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic() - start
        (output / 'result.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert report['gradient_gate_passed'], report['gradient_gate_failures']


if __name__ == '__main__':
    main()
