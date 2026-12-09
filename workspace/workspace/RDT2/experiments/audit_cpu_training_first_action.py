"""Compare CPU training-cache and freshly rendered first-scene policy outputs.

The model, noise and zero state match. JPEG seam pixels can differ; exact CPU
thread counts are logged. This is not CPU/NPU parity testing.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator

from models.normalizer import LinearNormalizer
from models.rdt_runner import RDTRunner
from rdt.sample import compute_action_errors


def main(threads=4):
    assert threads in [4, 16]
    torch.set_num_threads(threads)
    assert not torch.cuda.is_available()
    assets = Path('/data/s2/minseok/rdt2-assets')
    root = assets / 'evidence/cpu_training_20261108'
    rollout = json.loads((root / ('cpu_trained_step250_threads4_rollout.json' if threads == 4 else 'cpu_trained_step250_rollout.json')).read_text())
    assert rollout['actual_cpu_optimizer_updates_in_checkpoint'] == 250
    assert rollout['training_scene_initial_input_audit']['camera_interiors_bitwise_match_training_input']
    weights = Path(rollout['weights'])
    assert hashlib.file_digest(weights.open('rb'), 'sha256').hexdigest() == rollout['weights_sha256']
    records = torch.load(root / 'corrected_cpu_features.pt', weights_only=True, map_location='cpu', mmap=True)
    record = next(row for row in records['train'] if row['key'] == '151_0000')
    config = json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    model = RDTRunner(config['action_dim'], config['pred_horizon'],
                      {key: config[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']},
                      config['act_pos_emb_config'], state_dim=config['state_dim'], dtype=torch.float32)
    model.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu', mmap=True), strict=True)
    model.eval().requires_grad_(False)
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):
        params = torch.load(assets / 'rvq/umi_normalizer_wo_downsample_indentity_rot.pt',
                            map_location='cpu', weights_only=True)
    normalizer = LinearNormalizer(); normalizer.params_dict = params
    normalizer.requires_grad_(False)
    noise = torch.randn((1, 24, 20), generator=torch.Generator().manual_seed(20261108 + 151000))
    with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
        predicted = model.predict_action(lang_kv_cache=record['cache'], lang_attn_mask=record['mask'],
                                         state_tokens=record['states'], noisy_action=noise)
    expected = normalizer['action'].unnormalize(predicted.float())
    label = 'cpu_trained_step250_training_scene' if threads == 4 else 'cpu_trained_step250_threads16_training_scene'
    path = assets / f'evidence/paper_cpu_20261108/simulation/{label}/seed_151/action_000.npz'
    actual = torch.from_numpy(np.load(path)['actions']).reshape(1, 24, 20)
    assert torch.isfinite(expected).all() and torch.isfinite(actual).all()
    errors = compute_action_errors(Accelerator(cpu=True), actual, expected, 2)
    target_errors = compute_action_errors(Accelerator(cpu=True), expected, record['actions'], 2)
    actual_normalized = normalizer['action'].normalize(actual)
    report = {'completed': True, 'scope': __doc__, 'cpu_process_npu_access_denied': True,
              'npu_executions': 0, 'cuda_executions': 0, 'checkpoint_cpu_updates': 250,
              'normalized_output_relative_l2_difference': float((actual_normalized - predicted.float()).norm() / predicted.float().norm()),
              'action_position_rmse_difference_m': errors['action_mse_error_pos'] ** .5,
              'action_rotation_difference_degrees': errors['action_geodesic_error_rot'],
              'gripper_width_rmse_difference_m': errors['action_mse_error_width'] ** .5,
              'cached_input_prediction_vs_demonstration': target_errors,
              'rendered_input_vs_training_cache_output_errors': errors,
              'training_cache_conditioner_threads': 16, 'rendered_conditioner_threads': threads,
              'expert_threads_both_cases': threads,
              'audit_source_sha256': hashlib.file_digest(Path(__file__).open('rb'), 'sha256').hexdigest()}
    name = 'first_action_input_pipeline_audit.json' if threads == 4 else 'first_action_input_pipeline_threads16_audit.json'
    (root / name).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
