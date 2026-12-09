"""Collect state-triggered noisy teacher demonstrations with native left/right JPEGs."""
import hashlib
import json
import shutil
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np


def main():
    root = Path('/data/s2/minseok/rdt2-assets/evidence/cpu_reactive_teacher_20261108')
    control = json.loads((root / 'teacher_preflight.json').read_text())
    assert control['completed'] and control['stable_successes'] >= 2
    dataset = root / 'sim_dataset'; dataset.mkdir()
    candidates = {'train': list(range(1001, 1033)), 'heldout': list(range(1101, 1109))}
    paths = [Path(__file__), *[Path('experiments/rdt2_sim') / name for name in [
        'reactive_teacher_worker.py', 'paper_camera_worker.py', 'worker.py', 'bridge.py']]]
    hashes = {str(path): hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() for path in paths}
    registration = {'registered_utc': datetime.now(timezone.utc).isoformat(), 'scope': __doc__,
        'candidate_seeds': candidates, 'development_rollout_seeds': [41, 53, 67],
        'final_rollout_seeds': [1201, 1213, 1217, 1223, 1229], 'source_sha256': hashes,
        'frame_selection': 'Every24-step policy boundary before the teacher ends; all successful episode frames',
        'curation': 'Accept only15consecutive frames of original success AND both grasps; keep all failures',
        'labels': 'Clean privileged reactive oracle actions; executed exploration is separate',
        'learned_inputs': 'Only current rendered left,right RGB and task text; published zero state20',
        'exploration_translation_std_m': .004, 'exploration': 'Only above-handle XY approach; none during descent/grasp/lift',
        'npu_executions': 0}
    (root / 'dataset_registration.json').write_text(json.dumps(registration, indent=2) + '\n')
    instructions = {'sim_two_arm_lift': 'Lift the pot with both hands.'}
    (dataset / 'instructions.json').write_text(json.dumps(instructions, indent=2) + '\n')
    report = {'completed': False, 'episodes': [], 'accepted_samples': [], 'accepted_seeds': {'train': [], 'heldout': []}}
    with (root / 'collection_physics.log').open('w') as log:
        process = subprocess.Popen(['/workspace/workspace/.venv/bin/python', '-m',
                                    'experiments.rdt2_sim.reactive_teacher_worker'], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        for split, seeds in candidates.items():
            for seed in seeds:
                process.stdin.write(json.dumps({'command': 'reset', 'seed': seed, 'label': 'reactive_demonstrations'}) + '\n')
                process.stdin.flush(); observation = json.loads(process.stdout.readline()); episode_samples = []
                while not observation['done']:
                    before = observation; image = Path(before['image'])
                    query = before['metrics'].get('policy_queries', 0)
                    process.stdin.write(json.dumps({'command': 'expert'}) + '\n'); process.stdin.flush()
                    observation = json.loads(process.stdout.readline())
                    action = np.load(image.parent / f'oracle_{query:03d}.npy')
                    assert action.shape == (24, 20) and action.dtype == np.float32
                    key = f'{seed:04d}_{before["steps"]:04d}'; directory = dataset / key; directory.mkdir()
                    shutil.copy2(image, directory / 'image.jpg'); np.save(directory / 'action.npy', action)
                    meta = {'sub_task_instruction_key': 'sim_two_arm_lift', 'sim_seed': seed, 'sim_step': before['steps'],
                            'source': 'Privileged reactive teacher clean label, not a learned policy',
                            'image_camera_order': [1, 0], 'action_arm_order': [0, 1], 'executed_exploration_separate': True}
                    (directory / 'meta.json').write_text(json.dumps(meta, indent=2) + '\n')
                    episode_samples.append({'key': key, 'seed': seed, 'step': before['steps'], 'split': split})
                report['episodes'].append(dict(observation['metrics'], split=split))
                if observation['metrics']['stable_success']:
                    report['accepted_samples'].extend(episode_samples); report['accepted_seeds'][split].append(seed)
                (dataset / 'collection.json').write_text(json.dumps(report, indent=2) + '\n')
                print(json.dumps({'seed': seed, 'split': split, 'stable_success': observation['metrics']['stable_success'],
                                  'frames': len(episode_samples), 'completed_candidates': len(report['episodes'])}), flush=True)
        process.stdin.write(json.dumps({'command': 'close'}) + '\n'); process.stdin.flush()
        process.stdin.close(); assert process.wait() == 0
    report['splits'] = {}
    for split in candidates:
        directory = dataset / split / 'shards'; directory.mkdir(parents=True)
        path = directory / 'shard-000000.tar'
        samples = [row for row in report['accepted_samples'] if row['split'] == split]
        with tarfile.open(path, 'w') as archive:
            for row in samples:
                for name in ['image.jpg', 'action.npy', 'meta.json']:
                    archive.add(dataset / row['key'] / name, arcname=row['key'] + '.' + name)
        report['splits'][split] = {'frames': len(samples), 'successful_episodes': len(report['accepted_seeds'][split]),
                                  'sha256': hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()}
    assert all(hashlib.file_digest(Path(path).open('rb'), 'sha256').hexdigest() == digest for path, digest in hashes.items())
    report.update(completed=True, source_sha256=hashes, npu_executions=0,
                  dataset_qualified=len(report['accepted_seeds']['train']) >= 8 and len(report['accepted_seeds']['heldout']) >= 2)
    (dataset / 'collection.json').write_text(json.dumps(report, indent=2) + '\n')
    assert report['dataset_qualified'], report['accepted_seeds']


if __name__ == '__main__':
    main()
