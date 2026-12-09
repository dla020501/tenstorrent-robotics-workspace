"""Posthoc Qwen arithmetic repair: same CPU250 weights, references and simulation seeds.

This performs zero NPU optimizer updates. Scene53 is a development diagnostic;
the five final seeds were registered before CPU training, not chosen for success.
"""
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'
os.environ.pop('TT_METAL_WATCHER', None)

import numpy as np
import torch
import ttnn
import ttml
from PIL import Image

from experiments.rdt2_sim.bridge import decode_chunk
from experiments.rdt2_sim.repaired_frozen_conditioner import AccurateFrozenVision as MatrixCoreAttentionVision, AccurateFrozenLanguage as MatrixCoreAttentionLanguage
from tenstorrent.fm_policy import NativeFMPolicy
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    root = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_repair_20261112')
    reference_root = Path('/data/s2/minseok/rdt2-assets/evidence/native_cpu_weights_20261108')
    result = root / 'repaired_rollouts.json'; assert not result.exists()
    reference = json.loads((reference_root / 'cpu_reference.json').read_text()); assert reference['completed']
    for name, key in [('cpu_reference.pt', 'evidence_sha256'), ('cpu_noise_bank.pt', 'noise_bank_sha256')]:
        assert hashlib.file_digest((reference_root / name).open('rb'), 'sha256').hexdigest() == reference[key]
    weights = Path(reference['weights'])
    assert hashlib.file_digest(weights.open('rb'), 'sha256').hexdigest() == reference['weights_sha256']
    cases = torch.load(reference_root / 'cpu_reference.pt', map_location='cpu', weights_only=True)
    noise_bank = torch.load(reference_root / 'cpu_noise_bank.pt', map_location='cpu', weights_only=True)
    qualifications = Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108')
    for name in ['frozen_matrix_core_validation.json', 'frozen_attention_validation.json']:
        qualification = json.loads((qualifications / name).read_text())
        assert qualification['passed'] and qualification['all_declared_sources_unchanged']
        assert all(hashlib.file_digest(Path(path).open('rb'), 'sha256').hexdigest() == digest
                   for path, digest in qualification['source_sha256'].items())
    sources = [Path(__file__), Path('experiments/rdt2_sim/repaired_frozen_conditioner.py'), Path('experiments/rdt2_sim/precise_frozen_attention.py'), Path('experiments/rdt2_sim/sfpu_frozen_attention.py'), Path('experiments/rdt2_sim/precise_frozen_conditioner.py'), Path('experiments/rdt2_sim/frozen_matrix_core.py'),
        Path('experiments/rdt2_sim/frozen_attention.py'), Path('experiments/rdt2_sim/paper_camera_worker.py'),
        Path('experiments/rdt2_sim/worker.py'), Path('experiments/rdt2_sim/bridge.py'),
        *Path('tenstorrent').glob('*.py'), *Path('tenstorrent/kernels').rglob('*.cpp'), *Path('tenstorrent/kernels').rglob('*.hpp')]
    report = {'completed': False, 'scope': __doc__, 'registered_utc': datetime.now(timezone.utc).isoformat(),
        'posthoc_repair_evaluation': True, 'fix': 'Direct SFPU FP32 projection and QK/PV reduction plus FP32 GELU before BF16 output; BF16 module boundaries unchanged', 'training_device': 'CPU', 'cpu_updates_in_checkpoint': 250, 'npu_optimizer_updates': 0,
        'weights': str(weights), 'weights_sha256': reference['weights_sha256'], 'stage': 'opening PCI5',
        'source_sha256': {str(path): hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() for path in sources},
        'device': 'PCI5 only', 'camera_order': [1, 0], 'state': 'zero20', 'euler_steps': 5,
        'host_scope': 'Image/token preprocessing, fixed CPU-generated noise, physics and control mapping only; all learned model operations and unnormalization on NPU',
        'cpu_reference_report_sha256': hashlib.file_digest((reference_root / 'cpu_reference.json').open('rb'), 'sha256').hexdigest(),
        'numeric_gate': reference['npu_comparison_gate_registered_before_execution'],
        'comparisons': [], 'episodes': [], 'policy_queries': []}
    result.write_text(json.dumps(report, indent=2) + '\n')
    assert not device_handles()
    context = ttml.autograd.AutoContext.get_instance(); context.open_device([1, 1], [0])
    assert device_handles() == [5]; device = context.get_device()
    policy = NativeFMPolicy(device, weights=torch.load(weights, weights_only=True, map_location='cpu', mmap=True))
    policy.conditioner.vision.__class__ = MatrixCoreAttentionVision
    policy.conditioner.language.__class__ = MatrixCoreAttentionLanguage
    native_outputs = []
    for item in cases:
        case = item['case']; image = Image.open(case['image']).convert('RGB')
        raw = policy.prepare_inputs(image, case['instruction'])
        equal = {key: torch.equal(raw[key], item['raw_inputs'][key]) for key in ['input_ids', 'attention_mask', 'pixel_values', 'image_grid_thw']}
        report['stage'] = f'parity seed{case["seed"]} query{case["query"]}'
        comparison = {'seed': case['seed'], 'query': case['query'], 'role': case['role'], 'same_preprocessed_inputs_bitwise': equal}
        report['comparisons'].append(comparison); result.write_text(json.dumps(report, indent=2) + '\n')
        assert all(equal.values()), comparison
        output = policy.predict(image, case['instruction'], torch.zeros(20), item['noise'])
        ttnn.synchronize_device(device)
        normalized = ttnn.to_torch(output['normalized_actions']).reshape(1, 24, 20).float()
        actions = ttnn.to_torch(output['actions']).reshape(1, 24, 20).float()
        assert torch.isfinite(normalized).all() and torch.isfinite(actions).all()
        for label in ['fp32', 'bf16']:
            expected = item[f'normalized_{label}'].float()
            comparison[f'vs_cpu_{label}_normalized_nrmse'] = float((normalized.double() - expected.double()).norm() / expected.double().norm().clamp_min(1e-30))
            comparison[f'vs_cpu_{label}_normalized_max_abs'] = float((normalized - expected).abs().max())
            comparison[f'vs_cpu_{label}_relative_position_rmse_m'] = float((actions[..., [0, 1, 2, 10, 11, 12]] - item[f'actions_{label}'][..., [0, 1, 2, 10, 11, 12]]).square().mean().sqrt())
            actual_targets = decode_chunk([np.eye(4), np.eye(4)], actions.reshape(24, 20).numpy())
            expected_targets = decode_chunk([np.eye(4), np.eye(4)], item[f'actions_{label}'].reshape(24, 20).numpy())
            comparison[f'vs_cpu_{label}_tcp_target_position_rmse_m'] = float(np.mean([(a[:, :3, 3] - b[:, :3, 3]) ** 2 for a, b in zip(actual_targets, expected_targets)]) ** .5)
        result.write_text(json.dumps(report, indent=2) + '\n')
        comparison['existing_allclose_gate_passed'] = torch.allclose(normalized,item['normalized_fp32'],atol=.04,rtol=.04)
        comparison['existing_relative_gate_passed'] = comparison['vs_cpu_fp32_normalized_nrmse'] <= .03
        native_outputs.append(dict(case=case, normalized=normalized, actions=actions))
        context.reset_graph()
    torch.save(native_outputs, root / 'native_reference_outputs.pt')
    report['all_registered_numeric_gates_passed'] = all(row['existing_allclose_gate_passed'] and row['existing_relative_gate_passed'] for row in report['comparisons'])
    report['simulation_scope'] = 'One posthoc development diagnostic on scene53; runs even if numerical qualification fails, never promotes an unqualified backend'
    result.write_text(json.dumps(report, indent=2) + '\n')
    with (root / 'native_physics.log').open('w') as log:
        process = subprocess.Popen(['/workspace/workspace/.venv/bin/python', '-m', 'experiments.rdt2_sim.paper_camera_worker'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        for split, seeds in [('development_diagnostic', [53])]:
            for seed in seeds:
                process.stdin.write(json.dumps({'command': 'reset', 'seed': seed, 'label': f'qwen_repaired_cpu250_native_{split}'}) + '\n'); process.stdin.flush()
                obs = json.loads(process.stdout.readline()); query = 0
                if split == 'final':
                    case = next(item['case'] for item in cases if item['case']['seed'] == seed and item['case']['role'] == 'final_initial')
                    assert hashlib.file_digest(Path(obs['image']).open('rb'), 'sha256').hexdigest() == case['image_sha256']
                    assert obs['metrics']['initial_state_qpos'] == case['initial_state_qpos']
                while not obs['done']:
                    image = Image.open(obs['image']).convert('RGB'); noise = noise_bank[str(seed)][query]
                    ttnn.synchronize_device(device); begin = time.monotonic()
                    output = policy.predict(image, obs['instruction'], torch.zeros(20), noise)
                    ttnn.synchronize_device(device); seconds = time.monotonic() - begin
                    actions = ttnn.to_torch(output['actions']).reshape(24, 20)
                    assert torch.isfinite(actions).all()
                    report['policy_queries'].append({'split': split, 'seed': seed, 'query': query, 'seconds': seconds, 'image': obs['image']})
                    process.stdin.write(json.dumps({'command': 'chunk', 'actions': actions.tolist()}) + '\n'); process.stdin.flush()
                    obs = json.loads(process.stdout.readline()); query += 1; context.reset_graph()
                    report['stage'] = f'NPU {split} seed{seed} frame{obs["steps"]}/600'
                    result.write_text(json.dumps(report, indent=2) + '\n')
                    print(json.dumps({'stage': report['stage'], 'seconds': seconds, 'stable_success': obs['metrics']['stable_success']}), flush=True)
                report['episodes'].append(dict(obs['metrics'], split=split, video=str(Path(obs['image']).parent / 'rollout.mp4')))
                result.write_text(json.dumps(report, indent=2) + '\n')
        process.stdin.write(json.dumps({'command': 'close'}) + '\n'); process.stdin.flush(); process.stdin.close(); assert process.wait() == 0
    context.reset_graph(); ttml.close_device_mesh()
    assert all(hashlib.file_digest(Path(path).open('rb'), 'sha256').hexdigest() == digest for path, digest in report['source_sha256'].items())
    report['summary'] = {}
    for split in ['development_diagnostic']:
        rows = [row for row in report['episodes'] if row['split'] == split]
        report['summary'][split] = {'trials': len(rows), 'successes': sum(row['success'] for row in rows),
            'stable_successes': sum(row['stable_success'] for row in rows), 'maximum_lift_m': max(row['max_lift_m'] for row in rows)}
    report.update(completed=True, all_declared_sources_unchanged=True, stage='Repaired Qwen CPU250 weights NPU inference complete',
        finished_utc=datetime.now(timezone.utc).isoformat())
    result.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['summary'], indent=2), flush=True)


if __name__ == '__main__':
    main()
