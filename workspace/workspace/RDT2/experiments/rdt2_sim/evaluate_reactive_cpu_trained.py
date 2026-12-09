"""Closed-loop CPU inference using weights actually optimized on CPU.

Train-scene repetition is reported separately from development and final scenes.
Reactive demonstration fine-tuning, published left,right images and zero state20.
This is separate from the earlier timed-teacher CPU control.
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
    root = assets / 'evidence/cpu_reactive_teacher_20261108'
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
              'inference_autograd_disabled': True,
              'context_qualification': 'FP32 leaf flags retained under inference_mode; two recorded cases bitwise matched the frozen-flag path',
              'interim_rollout_used_for_checkpoint_selection': False,
              'weights_sha256': hashlib.file_digest(weights.open('rb'), 'sha256').hexdigest(),
              'source_sha256': hashes, 'episodes': [], 'policy_queries': [],
              'cpu_process_npu_access_denied': True, 'npu_executions': 0, 'cuda_executions': 0,
              'camera_order': [1, 0], 'action_arm_order': [0, 1],
              'not_a_matched_training_comparison': 'Reactive teacher/data,batch and LR differ from previous CPU/NPU experiments'}
    output.write_text(json.dumps(report, indent=2) + '\n')
    config = json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    processor = AutoProcessor.from_pretrained(assets / 'qwen_processor', padding_side='left',
                                            use_fast=True, local_files_only=True)
    qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        assets / 'rdt2_vq', local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation='sdpa').eval().requires_grad_(False)
    qualification = json.loads((assets / 'evidence/cpu_training_20261108/cpu_conditioner_prefix_qualification.json').read_text())
    assert qualification['passed'] and config['selected_layers'] == list(range(14))
    # Only these decoder KV tensors condition FM; later layers/text logits are unused.
    qwen.model.layers = torch.nn.ModuleList(qwen.model.layers[:14])
    qwen.lm_head = torch.nn.Identity()
    report['conditioner_cache_only_prefix'] = {
        'executed_decoder_layers': 14, 'text_logits_computed': False,
        'qualification': 'Two registered frames:all28 consumed K/V tensors bitwise equal to full28-layer forward'}
    expert = RDTRunner(config['action_dim'], config['pred_horizon'],
                       {key: config[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']},
                       config['act_pos_emb_config'], state_dim=config['state_dim'], dtype=torch.float32)
    expert.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True, mmap=True), strict=True)
    # Keep FP32 leaf flags; inference_mode below disables autograd.
    expert.eval()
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
                previous_path = root / 'cpu_trained_step250_rollout.json'
                if stage == 'final' and step == 250 and split == 'training_scene' and previous_path.exists():
                    previous = json.loads(previous_path.read_text())
                    assert previous['completed'] and previous['cpu_torch_threads'] == 16
                    assert len(previous['episodes']) == 1 and previous['episodes'][0]['seed'] == seed
                    saved = torch.load(previous['weights'], map_location='cpu', weights_only=True, mmap=True)
                    assert all(torch.equal(saved[name], value) for name, value in expert.state_dict().items())
                    del saved
                    assert all(hashlib.file_digest(Path(path).open('rb'), 'sha256').hexdigest() == digest
                               for path, digest in previous['source_sha256'].items())
                    report['episodes'].append(previous['episodes'][0]); report['policy_queries'].extend(previous['policy_queries'])
                    report['training_scene_initial_input_audit'] = previous['training_scene_initial_input_audit']
                    report['reused_interim_training_scene'] = {'source': str(previous_path), 'all_model_tensors_bitwise_equal': True}
                    output.write_text(json.dumps(report, indent=2) + '\n')
                    continue
                label = f'reactive_cpu_trained_{stage}_step{step}_threads16_{split}'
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
                        demonstration = json.loads((root / 'sim_dataset/collection.json').read_text())
                        scene = next(row for row in demonstration['episodes'] if row['seed'] == seed)
                        qpos_matches = obs['metrics']['initial_state_qpos'] == scene['initial_state_qpos']
                        report['training_scene_initial_input_audit'] = {
                            'seed': seed, 'decoded_image_bitwise_matches_native_training_input': image_matches,
                            'initial_simulator_qpos_exactly_matches_demonstration': qpos_matches,
                            'scope': 'Input-only diagnostic; no privileged demonstration action/state is supplied to the learned policy'}
                        output.write_text(json.dumps(report, indent=2) + '\n')
                        assert image_matches and qpos_matches, 'Native teacher/evaluator initial input mismatch'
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
                        if split == 'training_scene' and query == 0:
                            saved_features = torch.load(root / 'corrected_cpu_features.pt', map_location='cpu',
                                                        weights_only=True, mmap=True)
                            saved_case = next(row for row in saved_features['train'] if row['key'] == f'{seed:03d}_0000')
                            kv_equal = all(torch.equal(actual, expected) for pair, stored in zip(cache, saved_case['cache'])
                                           for actual, expected in zip(pair, stored))
                            report['training_scene_initial_input_audit']['all28_consumed_kv_tensors_bitwise_match_training_cache'] = kv_equal
                            assert kv_equal, 'Fresh CPU conditioning differs from identical training pixels/cache'
                            del saved_features, saved_case
                        with torch.autocast('cpu', dtype=torch.bfloat16):
                            normalized = expert.predict_action(lang_kv_cache=cache,
                                lang_attn_mask=raw['attention_mask'].bool(), state_tokens=torch.zeros(1, 1, 20),
                                noisy_action=noise)
                        actions = normalizer['action'].unnormalize(normalized.float()).reshape(24, 20)
                    assert torch.isfinite(actions).all()
                    assert not normalized.requires_grad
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
    training = json.loads(Path('/data/s2/minseok/rdt2-assets/evidence/cpu_reactive_teacher_20261108/training.json').read_text())
    if training['best_step'] not in [0, 1000]:
        main('latest1000')
