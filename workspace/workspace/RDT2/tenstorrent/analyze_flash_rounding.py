"""CPU-only audit of the pinned PyTorch CPU Flash BF16 boundaries.

This is a diagnostic oracle, never a fallback for native execution. Arithmetic
follows aten/native/cpu/FlashAttentionKernel.cpp at the installed Torch commit.
"""
import json
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from models.rdt_runner import RDTRunner


class FlashRounding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, scale):
        scores = (q.float() @ k.float().transpose(-1, -2)) * scale
        if mask is not None:
            scores = scores.masked_fill(~mask, -float('inf')) if mask.dtype == torch.bool else scores + mask
        maximum = scores.amax(-1, keepdim=True)
        maximum = torch.where(torch.isfinite(maximum), maximum, 0)
        exponential = (scores - maximum).exp()
        denominator = exponential.sum(-1, keepdim=True).clamp_min(1e-30)
        out = ((exponential.to(q.dtype).float() @ v.float()) / denominator).to(q.dtype)
        probability = (scores - (maximum + denominator.log())).exp()
        ctx.save_for_backward(q, k, v, out, probability)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, dy):
        q, k, v, out, p = ctx.saved_tensors
        delta = (dy.float() * out.float()).sum(-1, keepdim=True)
        ds = (p * ((dy.float() @ v.float().transpose(-1, -2)) - delta)).to(q.dtype).float()
        dq = ((ds @ k.float()) * ctx.scale).to(q.dtype)
        dk = ((ds.transpose(-1, -2) @ q.float()) * ctx.scale).to(k.dtype)
        dv = (p.to(q.dtype).float().transpose(-1, -2) @ dy.float()).to(v.dtype)
        return dq, dk, dv, None, None


def rounded_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    assert dropout_p == 0.0 and not is_causal and not enable_gqa
    return FlashRounding.apply(query, key, value, attn_mask, scale if scale is not None else query.shape[-1] ** -0.5)


def main():
    torch.set_num_threads(4)
    root = Path('outputs/tenstorrent/fm_device')
    inputs = torch.load(root / 'cpu_evidence.pt', weights_only=True, map_location='cpu')
    expected = torch.load(root / 'gradients.pt', weights_only=True, mmap=True, map_location='cpu')['expected']
    source = Path('outputs/tenstorrent/checkpoint')
    cfg = json.loads((source / 'source.json').read_text())['config']
    weights = torch.load((source / 'weights_path.txt').read_text(), weights_only=True, mmap=True, map_location='cpu')
    model = RDTRunner(cfg['action_dim'], cfg['pred_horizon'],
        {key: cfg[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']},
        cfg['act_pos_emb_config'], state_dim=cfg['state_dim'], dtype=torch.bfloat16)
    model.load_state_dict({name: value.to(torch.bfloat16) for name, value in weights.items()}, strict=True, assign=True)
    original = torch.nn.functional.scaled_dot_product_attention
    torch.nn.functional.scaled_dot_product_attention = rounded_sdpa
    t = inputs['timestep'].reshape(1, 1, 1)
    noisy = (inputs['actions'] * t + inputs['noise'] * (1 - t)).to(torch.bfloat16)
    prediction = model.predict_velocity(None, inputs['cache'], inputs['mask'], None,
                                        inputs['state'], noisy, inputs['timestep'])
    loss = torch.nn.functional.mse_loss(prediction.float(), (inputs['actions'] - inputs['noise']).float())
    loss.backward()
    torch.nn.functional.scaled_dot_product_attention = original
    gradients = {name: p.grad.detach() for name, p in model.named_parameters() if p.grad is not None}
    assert set(gradients) == set(expected)
    errors = {name: {'nrmse': ((value.float() - expected[name].float()).norm()
                         / expected[name].float().norm().clamp_min(1e-12)).item(),
                     'cosine': torch.nn.functional.cosine_similarity(value.float().flatten(),
                                expected[name].float().flatten(), dim=0).item()}
              for name, value in gradients.items()}
    report = {'npu_executions': 0, 'torch_version': torch.__version__, 'torch_commit': torch.version.git_version,
              'forward_nrmse': ((prediction.float() - inputs['expected_forward'].float()).norm()
                                / inputs['expected_forward'].float().norm()).item(),
              'loss': loss.item(), 'gradient_errors': errors,
              'failures': [name for name, e in errors.items() if e['nrmse'] > 0.08 or e['cosine'] < 0.995]}
    (root / 'flash_rounding_audit.json').write_text(json.dumps(report, indent=2))
    torch.save({'expected_forward': prediction.detach(), 'expected': gradients}, root / 'flash_rounding_cpu_evidence.pt')
    print(json.dumps({key: value for key, value in report.items() if key != 'gradient_errors'}, indent=2))


if __name__ == '__main__':
    main()
