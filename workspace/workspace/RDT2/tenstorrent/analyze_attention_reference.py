"""Compare two upstream PyTorch SDPA backends without opening an NPU.

Keep the original CPU Flash oracle. Independently record the mathematical
SDPA reference to distinguish operator errors from BF16 backend sensitivity.
"""
import json
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from models.rdt_runner import RDTRunner


def main():
    torch.set_num_threads(4)
    root = Path('outputs/tenstorrent/fm_device')
    inputs = torch.load(root / 'cpu_evidence.pt', weights_only=True, map_location='cpu')
    old = torch.load(root / 'gradients.pt', weights_only=True, mmap=True, map_location='cpu')['expected']
    source = Path('outputs/tenstorrent/checkpoint')
    metadata = json.loads((source / 'source.json').read_text())
    cfg = metadata['config']
    weights = torch.load((source / 'weights_path.txt').read_text(), weights_only=True, mmap=True, map_location='cpu')
    model = RDTRunner(cfg['action_dim'], cfg['pred_horizon'],
        {key: cfg[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']},
        cfg['act_pos_emb_config'], state_dim=cfg['state_dim'], dtype=torch.bfloat16)
    model.load_state_dict({name: value.to(torch.bfloat16) for name, value in weights.items()}, strict=True, assign=True)
    t = inputs['timestep'].reshape(1, 1, 1)
    noisy = (inputs['actions'] * t + inputs['noise'] * (1 - t)).to(torch.bfloat16)
    with torch.no_grad(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        flash = model.predict_velocity(None, inputs['cache'], inputs['mask'], None,
                                       inputs['state'], noisy, inputs['timestep'])
    torch.testing.assert_close(flash, inputs['expected_forward'], atol=0.0, rtol=0.0)
    with sdpa_kernel(SDPBackend.MATH):
        prediction = model.predict_velocity(None, inputs['cache'], inputs['mask'], None,
                                            inputs['state'], noisy, inputs['timestep'])
        loss = torch.nn.functional.mse_loss(prediction.float(), (inputs['actions'] - inputs['noise']).float())
        loss.backward()
    gradients = {name: p.grad.detach() for name, p in model.named_parameters() if p.grad is not None}
    assert set(gradients) == set(old)
    torch.save({'expected_forward': prediction.detach(), 'expected_loss': loss.detach(), 'expected': gradients},
               root / 'math_cpu_evidence.pt')
    errors = {}
    for name, value in gradients.items():
        a, b = value.float(), old[name].float()
        errors[name] = {'nrmse': ((a - b).norm() / b.norm().clamp_min(1e-12)).item(),
                       'cosine': torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()}
    report = {'npu_executions': 0, 'torch_version': torch.__version__,
              'flash_oracle_forward_exact': True, 'checkpoint_revision': metadata['revision'],
              'backends': ['PyTorch CPU Flash', 'PyTorch SDPA Math'], 'math_loss': loss.item(),
              'forward_nrmse': ((prediction.float() - inputs['expected_forward'].float()).norm()
                                / inputs['expected_forward'].float().norm()).item(),
              'original_thresholds': {'gradient_nrmse': 0.08, 'gradient_cosine': 0.995},
              'different_gradient_tensors': [name for name, e in errors.items()
                                             if e['nrmse'] > 0.08 or e['cosine'] < 0.995],
              'gradient_errors': errors}
    (root / 'attention_reference_audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != 'gradient_errors'}, indent=2))


if __name__ == '__main__':
    main()
