"""Closed-loop CPU inference using weights actually optimized on CPU.

Train-scene repetition is reported separately from development and final scenes.
The physics worker uses the corrected published left,right wrist-image order.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from models.normalizer import LinearNormalizer
from models.rdt_runner import RDTRunner


def main(stage='final'):
    torch.set_num_threads(16)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    assert torch.__version__ == '2.7.1+cpu' and not torch.cuda.is_available()
    assets = Path('/data/s2/minseok/rdt2-assets')
    root = assets / 'evidence/cpu_training_20261108'
    training = json.loads((root / 'training.json').read_text())
    registration = json.loads((root / 'registration.json').read_text())
    assert stage in ['step250', 'final', 'latest1000']
    if stage != 'step250':
        assert training['completed'] and training['actual_optimizer_updates'] == 1000
    else:
        assert training['actual_optimizer_updates'] >= 250
        assert any(row['step'] == 250 for row in training['validation'])
    output = root / {'final': 'cpu_trained_rollouts.json', 'step250': 'cpu_trained_step250_rollout.json',
                     'latest1000': 'cpu_trained_latest1000_rollout.json'}[stage]
    assert not output.exists(), 'Preserve completed and failed attempts'
    # Test an actually CPU-trained checkpoint even if validation prefers step0.
    step = (training['best_step'] if training['best_step'] > 0 else 1000) if stage == 'final' else 250
    weights = root / (('best_weights.pt' if training['best_step'] > 0 else 'weights_step_001000.pt')
                      if stage == 'final' else 'weights_step_000250.pt')
    if stage == 'latest1000':
        step = 1000
        weights = root / 'weights_step_001000.pt'
    paths = [Path(__file__), Path('experiments/rdt2_sim/paper_camera_worker.py'),
             Path('experiments/rdt2_sim/worker.py'), Path('experiments/rdt2_sim/bridge.py'),
             Path('models/rdt_runner.py'), *Path('models/rdt').glob('*.py')]
    hashes = {str(path): hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() for path in paths}
    report = {'completed': False, 'scope': __doc__, 'stage': 'loading CPU-trained policy',
              'registered_utc': datetime.now(timezone.utc).isoformat(),
              'actual_cpu_optimizer_updates_in_checkpoint': step, 'weights': str(weights),
              'evaluation_stage': stage, 'cpu_torch_threads': torch.get_num_threads(),
              'interim_rollout_used_for_checkpoint_selection': False,
              'weights_sha256': hashlib.file_digest(weights.open('rb'), 'sha256').hexdigest(),
              'source_sha256': hashes, 'episodes': [], 'policy_queries': [],
              'cpu_process_npu_access_denied': True, 'npu_executions': 0, 'cuda_executions': 0,
              'camera_order': [1, 0], 'action_arm_order': [0, 1],
              'not_an_inference_port_comparison': 'CPU training inputs/config differ from previous NPU training'}
    output.write_text(json.dumps(report, indent=2) + '\n')
    config = json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    processor = AutoProcessor.from_pretrained(assets / 'qwen_processor', padding_side='left',
                                            use_fast=True, local_files_only=True)
    qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        assets / 'rdt2_vq', local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation='sdpa').eval().requires_grad_(False)
    expert = RDTRunner(config['action_dim'], config['pred_horizon'],
                       {key: config[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']},
                       config['act_pos_emb_config'], state_dim=config['state_dim'], dtype=torch.float32)
    expert.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True, mmap=True), strict=True)
    expert.eval().requires_grad_(False)
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):
        params = torch.load(assets / 'rvq/umi_normalizer_wo_downsample_indentity_rot.pt',
                            map_location='cpu', weights_only=True)
    normalizer = LinearNormalizer(); normalizer.params_dict = params
    normalizer.requires_grad_(False)
    splits = {'training_scene': registration['memorization_rollout_seeds'],
              'development': registration['development_rollout_seeds'],
              'final': registration['final_rollout_seeds']}
    if stage != 'final':
        splits = {'training_scene': registration['memorization_rollout_seeds']}
    with (root / f'cpu_trained_{stage}_physics.log').open('w') as log:
        process = subprocess.Popen(['/workspace/workspace/.venv/bin/python', '-m',
                                    'experiments.rdt2_sim.paper_camera_worker'], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        for split, seeds in splits.items():
            for seed in seeds:
                if stage == 'final' and step == 250 and split == 'training_scene':
                    previous_path = root / 'cpu_trained_step250_rollout.json'
                    previous = json.loads(previous_path.read_text())
                    assert previous['completed']
                    prior_weights = torch.load(previous['weights'], map_location='cpu', weights_only=True, mmap=True)
                    current_weights = expert.state_dict()
                    assert set(prior_weights) == set(current_weights)
                    assert all(torch.equal(prior_weights[name], value) for name, value in current_weights.items())
                    del prior_weights, current_weights
                    assert previous['cpu_torch_threads'] == 16
                    assert len(previous['episodes']) == 1 and previous['episodes'][0]['seed'] == seed
                    for path, digest in previous['source_sha256'].items():
                        if Path(path).resolve() != Path(__file__).resolve():
                            assert hashlib.file_digest(Path(path).open('rb'), 'sha256').hexdigest() == digest
                        else:
                            assert hashlib.file_digest((root / 'source_step250_threads16.py').open('rb'), 'sha256').hexdigest() == digest
                    report['episodes'].append(previous['episodes'][0])
                    report['policy_queries'].extend(previous['policy_queries'])
                    report['reused_interim_training_scene'] = {
                        'source': str(previous_path), 'seed': seed, 'all_model_tensors_bitwise_equal': True,
                        'reason': 'Same selected250-update weights,16threads,image/noise/physics; retain completed artifacts instead of overwriting/repeating'}
                    report['training_scene_initial_input_audit'] = previous['training_scene_initial_input_audit']
                    output.write_text(json.dumps(report, indent=2) + '\n')
                    continue
                label = f'cpu_trained_{stage}_step{step}_threads16_{split}'
                process.stdin.write(json.dumps({'command': 'reset', 'seed': seed, 'label': label}) + '\n')
                process.stdin.flush(); obs = json.loads(process.stdout.readline())
                query = 0
                while not obs['done']:
                    begin = time.monotonic()
                    image = Image.open(obs['image']).convert('RGB')
                    if split == 'training_scene' and query == 0:
                        cached = next(row for row in training['cache_records']
                                      if row['split'] == 'train' and row['key'] == f'{seed:03d}_0000')
                        image_matches = hashlib.sha256(image.tobytes()).hexdigest() == cached['corrected_image_sha256']
                        demonstration = json.loads((assets / 'evidence/three_hour_20261108/short_yaw_run/sim_dataset/collection.json').read_text())
                        scene = next(row for row in demonstration['episodes'] if row['seed'] == seed)
                        qpos_matches = obs['metrics']['initial_state_qpos'] == scene['initial_state_qpos']
                        old_image = np.asarray(Image.open(assets / f'evidence/three_hour_20261108/short_yaw_run/sim_dataset/{seed:03d}_0000/image.jpg').convert('RGB'))
                        corrected = np.concatenate([old_image[:, 384:], old_image[:, :384]], axis=1)
                        difference = np.abs(np.asarray(image).astype(np.float32) - corrected.astype(np.float32))
                        changed_columns = np.flatnonzero(difference.max(axis=(0, 2)) > 0).tolist()
                        interior_matches = set(changed_columns) <= {0, 383, 384, 767}
                        report['training_scene_initial_input_audit'] = {
                            'seed': seed, 'decoded_image_bitwise_matches_corrected_training_input': image_matches,
                            'initial_simulator_qpos_exactly_matches_demonstration': qpos_matches,
                            'camera_interiors_bitwise_match_training_input': interior_matches,
                            'jpeg_changed_columns': changed_columns,
                            'pixel_mean_abs_difference': float(difference.mean()),
                            'pixel_rmse': float(np.sqrt((difference ** 2).mean())),
                            'scope': 'Diagnostic image comparison only; no demonstration action/state is fed to the learned policy. JPEG chroma interpolation differs at four edge/seam columns.'}
                        output.write_text(json.dumps(report, indent=2) + '\n')
                        assert interior_matches and qpos_matches, 'Training-scene reset differs from the recorded demonstration'
                    messages = [{'role': 'user', 'content': [{'type': 'image'},
                                                            {'type': 'text', 'text': obs['instruction']}]}]
                    text = processor.apply_chat_template(messages, add_generation_prompt=False)
                    text += '<|im_start|>assistant\n<|quad_start|>'
                    raw = dict(processor(text=[text], images=[[image]], return_tensors='pt', padding=True))
                    generator = torch.Generator().manual_seed(20261108 + seed * 1000 + query)
                    noise = torch.randn((1, 24, 20), generator=generator)
                    with torch.inference_mode():
                        features = qwen(**raw, use_cache=True)
                        cache = [features.past_key_values[index] for index in config['selected_layers']]
                        with torch.autocast('cpu', dtype=torch.bfloat16):
                            normalized = expert.predict_action(lang_kv_cache=cache,
                                lang_attn_mask=raw['attention_mask'].bool(), state_tokens=torch.zeros(1, 1, 20),
                                noisy_action=noise)
                        actions = normalizer['action'].unnormalize(normalized.float()).reshape(24, 20)
                    assert torch.isfinite(actions).all()
                    seconds = time.monotonic() - begin
                    report['policy_queries'].append({'split': split, 'seed': seed, 'query': query,
                                                     'seconds': seconds, 'image': obs['image']})
                    process.stdin.write(json.dumps({'command': 'chunk', 'actions': actions.tolist()}) + '\n')
                    process.stdin.flush(); obs = json.loads(process.stdout.readline()); query += 1
                    report['stage'] = f'CPU-trained {split} seed{seed} frame{obs["steps"]}/600'
                    output.write_text(json.dumps(report, indent=2) + '\n')
                    print(json.dumps({'split': split, 'seed': seed, 'query': query,
                                      'success': obs['metrics']['success'],
                                      'stable_success': obs['metrics']['stable_success'], 'seconds': seconds}), flush=True)
                metrics = dict(obs['metrics'], split=split, video=str(Path(obs['image']).parent / 'rollout.mp4'))
                report['episodes'].append(metrics)
                output.write_text(json.dumps(report, indent=2) + '\n')
        process.stdin.write(json.dumps({'command': 'close'}) + '\n'); process.stdin.flush()
        process.stdin.close(); assert process.wait() == 0
    assert all(hashlib.file_digest(Path(path).open('rb'), 'sha256').hexdigest() == digest
               for path, digest in hashes.items())
    report['summary'] = {}
    for split in splits:
        rows = [row for row in report['episodes'] if row['split'] == split]
        report['summary'][split] = {'episodes': len(rows), 'successes': sum(row['success'] for row in rows),
                                    'stable_successes': sum(row['stable_success'] for row in rows),
                                    'maximum_lift_m': max(row['max_lift_m'] for row in rows)}
    report.update(completed=True, all_declared_sources_unchanged=True,
                  finished_utc=datetime.now(timezone.utc).isoformat(), stage='CPU-trained CPU rollout evaluation complete')
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['summary'], indent=2), flush=True)


if __name__ == '__main__':
    main()
    training = json.loads(Path('/data/s2/minseok/rdt2-assets/evidence/cpu_training_20261108/training.json').read_text())
    if training['best_step'] not in [0, 1000]:
        main('latest1000')
