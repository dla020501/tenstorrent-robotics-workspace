"""Reproduce saved CPU validation and identify which gripper modes disagree."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import json
from pathlib import Path
import torch
from accelerate import Accelerator
from models.normalizer import LinearNormalizer
from models.rdt_runner import RDTRunner
from rdt.sample import compute_action_errors


def main():
    torch.set_num_threads(16)
    assert not torch.cuda.is_available()
    assets = Path('/data/s2/minseok/rdt2-assets')
    root = assets / 'evidence/cpu_training_20261108'
    training = json.loads((root / 'training.json').read_text())
    records = torch.load(root / 'corrected_cpu_features.pt', weights_only=True, map_location='cpu', mmap=True)['heldout']
    config = json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    expert = RDTRunner(config['action_dim'], config['pred_horizon'],
                       {key: config[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']},
                       config['act_pos_emb_config'], state_dim=config['state_dim'], dtype=torch.float32)
    expert.eval().requires_grad_(False)
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):
        params = torch.load(assets / 'rvq/umi_normalizer_wo_downsample_indentity_rot.pt',
                            map_location='cpu', weights_only=True)
    normalizer = LinearNormalizer(); normalizer.params_dict = params
    normalizer.requires_grad_(False)
    accelerator = Accelerator(cpu=True)
    report = {'completed': False, 'scope': __doc__, 'npu_executions': 0, 'cuda_executions': 0,
              'open_mode_threshold_m': .044, 'records': [], 'reproduced_summary': {}}
    for step in [250, 500]:
        expert.load_state_dict(torch.load(root / f'weights_step_{step:06d}.pt', weights_only=True,
                                         map_location='cpu', mmap=True), strict=True)
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026110837)
            for record in records:
                inputs = dict(lang_kv_cache=record['cache'], lang_attn_mask=record['mask'], state_tokens=record['states'])
                with torch.autocast('cpu', dtype=torch.bfloat16):
                    loss = expert.compute_loss(action_gt=record['normalized'], **inputs)
                    noise = torch.randn(record['actions'].shape)
                    normalized = expert.predict_action(noisy_action=noise, **inputs)
                prediction = normalizer['action'].unnormalize(normalized.float())
                errors = compute_action_errors(accelerator, prediction, record['actions'], 2)
                errors.update(flow_loss=float(loss), normalized_action_mse=float(
                    torch.nn.functional.mse_loss(normalized.float(), record['normalized'])))
                row = {'checkpoint': step, 'key': record['key'], 'sim_step': record['meta']['sim_step'],
                       'target_widths_m': record['actions'][..., [9, 19]].mean(dim=(0, 1)).tolist(),
                       'predicted_widths_m': prediction[..., [9, 19]].mean(dim=(0, 1)).tolist(),
                       'gripper_mode_disagreement_fraction': float(((prediction[..., [9, 19]] > .044) !=
                            (record['actions'][..., [9, 19]] > .044)).float().mean()), **errors}
                report['records'].append(row)
        rows = [row for row in report['records'] if row['checkpoint'] == step]
        summary = {key: sum(row[key] for row in rows) / len(rows) for key in errors}
        expected = next(row for row in training['validation'] if row['step'] == step)
        assert all(abs(value - expected[key]) < 1e-7 for key, value in summary.items()), (step, summary, expected)
        report['reproduced_summary'][str(step)] = summary
        print(json.dumps({'checkpoint': step, 'wrong_mode_frames': [row for row in rows if row['gripper_mode_disagreement_fraction'] > 0]}), flush=True)
    report.update(completed=True, saved_weights_reproduce_logged_validation=True, validation_reproduction_absolute_tolerance=1e-7)
    (root / 'validation_mode_diagnostic.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
