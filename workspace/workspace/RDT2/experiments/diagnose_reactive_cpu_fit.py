"""Posthoc training/heldout action reconstruction at CPU updates 250 and 1000.

Uses a new fixed per-record noise and batch16, distinct from the logged per-frame
validation. Does not select checkpoints or change the primary simulation tests.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
from pathlib import Path

import torch
from accelerate import Accelerator

from models.normalizer import LinearNormalizer
from models.rdt_runner import RDTRunner
from rdt.sample import compute_action_errors


def main():
    torch.set_num_threads(16)
    torch.set_num_interop_threads(1)
    assert torch.__version__ == '2.7.1+cpu' and not torch.cuda.is_available()
    assets = Path('/data/s2/minseok/rdt2-assets')
    root = assets / 'evidence/cpu_reactive_teacher_20261108'
    training = json.loads((root / 'training.json').read_text())
    assert training['completed'] and training['actual_optimizer_updates'] == 1000
    output = root / 'training_fit_diagnostic.json'; assert not output.exists()
    records = torch.load(root / 'corrected_cpu_features.pt', weights_only=True, map_location='cpu', mmap=True)
    config = json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    expert = RDTRunner(config['action_dim'], config['pred_horizon'],
        {key: config[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']},
        config['act_pos_emb_config'], state_dim=config['state_dim'], dtype=torch.float32).eval()
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):
        params = torch.load(assets / 'rvq/umi_normalizer_wo_downsample_indentity_rot.pt', map_location='cpu', weights_only=True)
    normalizer = LinearNormalizer(); normalizer.params_dict = params; normalizer.requires_grad_(False)
    accelerator = Accelerator(cpu=True)
    sources = [Path(__file__), Path('models/rdt_runner.py'), Path('rdt/sample.py'), *Path('models/rdt').glob('*.py')]
    report = {'completed': False, 'scope': __doc__, 'posthoc': True, 'used_for_checkpoint_selection': False,
        'cpu_process_npu_access_denied': True, 'npu_executions': 0, 'cuda_executions': 0,
        'batch': 16, 'euler_steps': 5, 'source_sha256': {str(path): hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() for path in sources},
        'weights_sha256': {}, 'records': []}
    for step in [250, 1000]:
        weights = root / f'weights_step_{step:06d}.pt'
        expert.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu', mmap=True), strict=True)
        report['weights_sha256'][str(step)] = hashlib.file_digest(weights.open('rb'), 'sha256').hexdigest()
        for split, all_rows in records.items():
            for start in range(0, len(all_rows), 16):
                rows = all_rows[start:start + 16]
                cache = [tuple(torch.cat([row['cache'][layer][part] for row in rows]) for part in range(2)) for layer in range(14)]
                noise = torch.cat([torch.randn(row['actions'].shape, generator=torch.Generator().manual_seed(
                    2026110861 + row['meta']['sim_seed'] * 1000 + row['meta']['sim_step'] // 24)) for row in rows])
                with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
                    normalized = expert.predict_action(lang_kv_cache=cache, lang_attn_mask=torch.cat([row['mask'] for row in rows]),
                        state_tokens=torch.cat([row['states'] for row in rows]), noisy_action=noise)
                predicted = normalizer['action'].unnormalize(normalized.float())
                assert torch.isfinite(predicted).all()
                for index, row in enumerate(rows):
                    pred = predicted[index:index + 1]
                    errors = compute_action_errors(accelerator, pred, row['actions'], 2)
                    report['records'].append(dict(cpu_updates=step, split=split, key=row['key'],
                        normalized_action_mse=float(torch.nn.functional.mse_loss(normalized[index:index + 1].float(), row['normalized'])),
                        gripper_mode_disagreement_fraction=float(((pred[..., [9, 19]] > .044) != (row['actions'][..., [9, 19]] > .044)).float().mean()),
                        target_mean_gripper_widths_m=row['actions'][..., [9, 19]].mean(dim=(0, 1)).tolist(),
                        predicted_mean_gripper_widths_m=pred[..., [9, 19]].mean(dim=(0, 1)).tolist(), **errors))
                output.write_text(json.dumps(report, indent=2) + '\n')
                print(json.dumps({'step': step, 'split': split, 'frames_done': min(start + 16, len(all_rows))}), flush=True)
    report['summary'] = {}
    for step in [250, 1000]:
        report['summary'][str(step)] = {}
        for split in records:
            rows = [row for row in report['records'] if row['cpu_updates'] == step and row['split'] == split]
            metrics = {key: sum(row[key] for row in rows) / len(rows) for key in [
                'normalized_action_mse', 'action_mse_error_pos', 'action_geodesic_error_rot', 'action_mse_error_width', 'gripper_mode_disagreement_fraction']}
            metrics.update(frames=len(rows), position_rmse_m=metrics['action_mse_error_pos'] ** .5,
                gripper_width_rmse_m=metrics['action_mse_error_width'] ** .5)
            report['summary'][str(step)][split] = metrics
    assert all(hashlib.file_digest(Path(path).open('rb'), 'sha256').hexdigest() == digest for path, digest in report['source_sha256'].items())
    report.update(completed=True, all_declared_sources_unchanged=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['summary'], indent=2), flush=True)


if __name__ == '__main__':
    main()
