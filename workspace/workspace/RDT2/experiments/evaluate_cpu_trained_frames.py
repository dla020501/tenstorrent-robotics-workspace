"""CPU-trained train/heldout action errors, with a separate Euler-step diagnostic.

Neither these metrics nor the 20-step diagnostic change the registered primary
five-step closed-loop evaluation or select a different checkpoint.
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
    assert not torch.cuda.is_available()
    assets = Path('/data/s2/minseok/rdt2-assets')
    root = assets / 'evidence/cpu_training_20261108'
    training = json.loads((root / 'training.json').read_text())
    assert training['completed'] and training['actual_optimizer_updates'] == 1000
    output = root / 'offline_trained_frames.json'
    assert not output.exists()
    selected_step = training['best_step'] if training['best_step'] > 0 else 1000
    weights = root / ('best_weights.pt' if training['best_step'] > 0 else 'weights_step_001000.pt')
    records = torch.load(root / 'corrected_cpu_features.pt', weights_only=True, map_location='cpu', mmap=True)
    config = json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    expert = RDTRunner(config['action_dim'], config['pred_horizon'],
                       {key: config[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']},
                       config['act_pos_emb_config'], state_dim=config['state_dim'], dtype=torch.float32)
    expert.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu', mmap=True), strict=True)
    expert.eval().requires_grad_(False)
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):
        params = torch.load(assets / 'rvq/umi_normalizer_wo_downsample_indentity_rot.pt',
                            map_location='cpu', weights_only=True)
    normalizer = LinearNormalizer(); normalizer.params_dict = params
    normalizer.requires_grad_(False)
    report = {'completed': False, 'scope': __doc__, 'cpu_process_npu_access_denied': True,
              'npu_executions': 0, 'cuda_executions': 0, 'cpu_expert_threads': 16,
              'selected_checkpoint_cpu_updates': selected_step,
              'weights_sha256': hashlib.file_digest(weights.open('rb'), 'sha256').hexdigest(),
              'primary_euler_steps': 5, 'diagnostic_euler_steps': 20, 'records': [],
              'posthoc_diagnostic': '20-step analysis motivated by the step250 flow-loss/action-error gap; no primary rollout or checkpoint-selection changes',
              'source_sha256': {str(path): hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()
                                for path in [Path(__file__), Path('models/rdt_runner.py'), Path('rdt/sample.py'), *Path('models/rdt').glob('*.py')]}}
    accelerator = Accelerator(cpu=True)
    for split, rows in records.items():
        for record in rows:
            seed = 20261108 + record['meta']['sim_seed'] * 1000 + record['meta']['sim_step'] // 24
            noise = torch.randn((1, 24, 20), generator=torch.Generator().manual_seed(seed))
            for steps in [5, 20]:
                expert.num_inference_timesteps = steps
                with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
                    normalized = expert.predict_action(lang_kv_cache=record['cache'],
                        lang_attn_mask=record['mask'], state_tokens=record['states'], noisy_action=noise.clone())
                prediction = normalizer['action'].unnormalize(normalized.float())
                assert torch.isfinite(prediction).all()
                metrics = compute_action_errors(accelerator, prediction, record['actions'], 2)
                report['records'].append(dict(split=split, key=record['key'], seed=seed, euler_steps=steps,
                    target_mean_gripper_widths_m=record['actions'][..., [9, 19]].mean(dim=(0, 1)).tolist(),
                    predicted_mean_gripper_widths_m=prediction[..., [9, 19]].mean(dim=(0, 1)).tolist(),
                    gripper_mode_disagreement_fraction=float(((prediction[..., [9, 19]] > .044) !=
                                                              (record['actions'][..., [9, 19]] > .044)).float().mean()),
                    **metrics))
            output.write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps({'split': split, 'key': record['key']}), flush=True)
    report['summary'] = {}
    for split in records:
        report['summary'][split] = {}
        for steps in [5, 20]:
            rows = [row for row in report['records'] if row['split'] == split and row['euler_steps'] == steps]
            metrics = {key: sum(row[key] for row in rows) / len(rows) for key in [
                'action_mse_error', 'action_mse_error_pos', 'action_geodesic_error_rot', 'action_mse_error_width']}
            metrics.update(position_rmse_m=metrics['action_mse_error_pos'] ** .5,
                           gripper_width_rmse_m=metrics['action_mse_error_width'] ** .5, frames=len(rows))
            report['summary'][split][str(steps)] = metrics
    assert all(hashlib.file_digest(Path(path).open('rb'), 'sha256').hexdigest() == digest
               for path, digest in report['source_sha256'].items())
    report.update(completed=True, all_declared_sources_unchanged=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['summary'], indent=2), flush=True)


if __name__ == '__main__':
    main()
