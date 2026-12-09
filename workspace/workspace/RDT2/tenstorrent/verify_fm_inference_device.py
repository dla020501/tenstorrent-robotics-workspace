"""Bounded native five-step FM inference against the original full model.

Uses nonzero-state synthetic KV and recorded real-image CPU Qwen KV. This
does not qualify native Qwen conditioning or robot quality. Only PCI 5 opens.
"""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
from models.rdt_runner import RDTRunner
from tenstorrent.ttml_fm import TTMLFMExpert
from tenstorrent.verify_fm_device import make_native_fixture, device_handles


def main():
    torch.set_num_threads(4)
    source = Path('outputs/tenstorrent/checkpoint')
    cfg = json.loads((source / 'source.json').read_text())['config']
    weights = torch.load((source / 'weights_path.txt').read_text(), weights_only=True, mmap=True, map_location='cpu')
    fixtures = [('synthetic', torch.load('outputs/tenstorrent/fm_device/cpu_evidence.pt', weights_only=True, map_location='cpu')),
                ('real', torch.load('outputs/tenstorrent/real_fixture/fm_inputs.pt', weights_only=True, map_location='cpu'))]
    cpu = RDTRunner(cfg['action_dim'], cfg['pred_horizon'],
        {key: cfg[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']},
        cfg['act_pos_emb_config'], state_dim=cfg['state_dim'], dtype=torch.bfloat16)
    cpu.load_state_dict({name: value.to(torch.bfloat16) for name, value in weights.items()}, strict=True, assign=True)
    cases = [(name, e, cpu.predict_action(lang_kv_cache=e['cache'], lang_attn_mask=e['mask'],
                                         state_tokens=e['state'], noisy_action=e['noise'])) for name, e in fixtures]
    del cpu
    output = Path('outputs/tenstorrent/fm_inference_device/direct_sfpu_attention')
    output.mkdir(exist_ok=True)
    report = {'passed': False, 'pid': os.getpid(), 'restricted_pci_device': 5,
              'inference_steps': cfg['noise_scheduler']['num_inference_timesteps'],
              'scope': 'Full pretrained FM expert, synthetic KV and recorded CPU real-image Qwen KV; explicit initial noise',
              'cases': [],
              'thresholds': {'atol': 0.04, 'rtol': 0.04, 'nrmse': 0.03},
              'source_sha256': {name: hashlib.sha256(Path('tenstorrent', name).read_bytes()).hexdigest()
                                for name in ['ttml_fm.py', 'ttml_ops.py', 'ttml_attention.py', 'ttml_linear.py']},
              'direct_linear_source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [Path('tenstorrent/sfpu_linear.py'), *sorted(Path('tenstorrent/kernels').glob('sfpu_linear_*.cpp'))]}}
    (output / 'result.json').write_text(json.dumps(report, indent=2))
    assert not device_handles(), device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1, 1], [0])
    try:
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5]
        model = TTMLFMExpert(cfg, weights)
        for name, e, expected in cases:
            inputs, _, cache, mask = make_native_fixture(e, cfg, context.get_device(), model.padded_tokens)
            mode = context.get_gradient_mode()
            prediction = model.predict_action(inputs[0], inputs[2], cache, mask)
            assert context.get_gradient_mode() == mode and not prediction.get_requires_grad()
            assert all(parameter.get_requires_grad() for parameter in model.parameters.values())
            observed = torch.from_numpy(prediction.to_numpy(ttnn.float32)).reshape_as(expected)
            record = {'fixture': name, 'condition_tokens': e['mask'].shape[-1],
                      'nrmse': ((observed - expected.float()).norm() / expected.float().norm()).item(),
                      'max_abs': (observed - expected.float()).abs().max().item()}
            report['cases'].append(record)
            torch.save({'expected': expected, 'actual': observed, 'initial_noise': e['noise']}, output / f'evidence_{name}.pt')
            torch.testing.assert_close(observed, expected.float(), atol=0.04, rtol=0.04)
            assert record['nrmse'] <= 0.03
            context.reset_graph()
        report['passed'] = True
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic() - start
        (output / 'result.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
