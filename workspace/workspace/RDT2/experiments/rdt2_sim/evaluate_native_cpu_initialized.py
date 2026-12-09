"""Paired NPU simulation before/after200 NPU updates from CPU250 initialization.

The five seeds, training recipe and final checkpoint were fixed before baseline
execution. No successes are used to select weights or change the training run.
"""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'
os.environ.pop('TT_METAL_WATCHER', None)

import torch
import ttnn
import ttml
from PIL import Image

from experiments.rdt2_sim.frozen_attention import MatrixCoreAttentionVision, MatrixCoreAttentionLanguage
from tenstorrent.fm_policy import NativeFMPolicy
from tenstorrent.verify_fusion_device import device_handles


def main(phase='before'):
    assert phase in ['before', 'after200']; torch.set_num_threads(4)
    root = Path('/data/s2/minseok/rdt2-assets/evidence/native_cpu_initialized_20261108')
    plan = json.loads((root / 'registration.json').read_text()); seeds = plan['paired_evaluation_seeds']
    output_path = root / f'rollouts_{phase}.json'; assert not output_path.exists()
    baseline = None
    if phase == 'before':
        weights = Path(plan['initial_weights']); weight_hash = plan['initial_weights_sha256']
        bank = {str(seed): torch.stack([torch.randn((1, 24, 20), generator=torch.Generator().manual_seed(
            20261108 + seed * 1000 + query)) for query in range(25)]) for seed in seeds}
        torch.save(bank, root / 'paired_noise_bank.pt')
    else:
        training = json.loads((root / 'sim_training.json').read_text()); assert training['completed'] and training['completed_steps'] == 200
        weights = Path(training['trained_weights']['path']); weight_hash = training['trained_weights']['sha256']
        baseline = json.loads((root / 'rollouts_before.json').read_text()); assert baseline['completed']
        bank = torch.load(root / 'paired_noise_bank.pt', weights_only=True, map_location='cpu')
        assert hashlib.file_digest((root / 'paired_noise_bank.pt').open('rb'), 'sha256').hexdigest() == baseline['noise_bank_sha256']
    assert hashlib.file_digest(weights.open('rb'), 'sha256').hexdigest() == weight_hash
    sources = [Path(__file__), root / 'registration.json', Path('experiments/rdt2_sim/paper_camera_worker.py'),
        Path('experiments/rdt2_sim/worker.py'), Path('experiments/rdt2_sim/bridge.py'),
        Path('experiments/rdt2_sim/frozen_matrix_core.py'), Path('experiments/rdt2_sim/frozen_attention.py'),
        *Path('tenstorrent').glob('*.py'), *Path('tenstorrent/kernels').rglob('*.cpp'), *Path('tenstorrent/kernels').rglob('*.hpp')]
    report = {'completed': False, 'scope': __doc__, 'phase': phase, 'stage': 'opening PCI5',
        'cpu_initialization_updates': 250, 'native_updates': 0 if phase == 'before' else 200,
        'weights': str(weights), 'weights_sha256': weight_hash, 'seeds': seeds, 'episodes': [], 'policy_queries': [],
        'source_sha256': {str(path): hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() for path in sources},
        'noise_bank_sha256': hashlib.file_digest((root / 'paired_noise_bank.pt').open('rb'), 'sha256').hexdigest(),
        'checkpoint_selection': 'fixed CPU250 initialization and fixed NPU200 endpoint; no task-based selection',
        'npu_model_operations': 'Qwen+FM+unnormalization on PCI5; CPU only image/token preprocessing,RNG,physics/control mapping'}
    output_path.write_text(json.dumps(report, indent=2) + '\n'); assert not device_handles()
    context = ttml.autograd.AutoContext.get_instance(); context.open_device([1, 1], [0])
    assert device_handles() == [5]; device = context.get_device()
    policy = NativeFMPolicy(device, weights=torch.load(weights, weights_only=True, map_location='cpu', mmap=True))
    policy.conditioner.vision.__class__ = MatrixCoreAttentionVision; policy.conditioner.language.__class__ = MatrixCoreAttentionLanguage
    with (root / f'physics_{phase}.log').open('w') as log:
        process = subprocess.Popen(['/workspace/workspace/.venv/bin/python', '-m', 'experiments.rdt2_sim.paper_camera_worker'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        for seed in seeds:
            process.stdin.write(json.dumps({'command': 'reset', 'seed': seed, 'label': f'cpu250_native200_{phase}'}) + '\n'); process.stdin.flush()
            obs = json.loads(process.stdout.readline()); query = 0
            image_hash = hashlib.file_digest(Path(obs['image']).open('rb'), 'sha256').hexdigest()
            if baseline:
                original = next(row for row in baseline['episodes'] if row['seed'] == seed)
                assert image_hash == original['initial_image_sha256'] and obs['metrics']['initial_state_qpos'] == original['initial_state_qpos']
            while not obs['done']:
                image = Image.open(obs['image']).convert('RGB'); ttnn.synchronize_device(device); begin = time.monotonic()
                output = policy.predict(image, obs['instruction'], torch.zeros(20), bank[str(seed)][query])
                ttnn.synchronize_device(device); seconds = time.monotonic() - begin
                actions = ttnn.to_torch(output['actions']).reshape(24, 20); assert torch.isfinite(actions).all()
                report['policy_queries'].append({'seed': seed, 'query': query, 'seconds': seconds, 'image': obs['image']})
                process.stdin.write(json.dumps({'command': 'chunk', 'actions': actions.tolist()}) + '\n'); process.stdin.flush()
                obs = json.loads(process.stdout.readline()); query += 1; context.reset_graph()
                report['stage'] = f'NPU {phase} seed{seed} frame{obs["steps"]}/600'; output_path.write_text(json.dumps(report, indent=2) + '\n')
                print(json.dumps({'stage': report['stage'], 'stable_success': obs['metrics']['stable_success']}), flush=True)
            report['episodes'].append(dict(obs['metrics'], initial_image_sha256=image_hash,
                video=str(Path(obs['image']).parent / 'rollout.mp4')))
        process.stdin.write(json.dumps({'command': 'close'}) + '\n'); process.stdin.flush(); process.stdin.close(); assert process.wait() == 0
    context.reset_graph(); ttml.close_device_mesh()
    assert all(hashlib.file_digest(Path(path).open('rb'), 'sha256').hexdigest() == digest for path, digest in report['source_sha256'].items())
    report.update(completed=True, all_declared_sources_unchanged=True, stage=f'NPU paired {phase} simulation complete',
        successes=sum(row['success'] for row in report['episodes']), stable_successes=sum(row['stable_success'] for row in report['episodes']))
    output_path.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
