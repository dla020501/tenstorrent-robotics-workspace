"""Replay recorded CPU/NPU actions to isolate physics determinism from policy.

No learned model or NPU execution. Same scene53, identical action chunks; compare
initial pixels and every saved measured TCP anchor to the original trajectories.
"""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np


def main():
    root = Path('/data/s2/minseok/rdt2-assets/evidence/native_cpu_weights_20261108')
    output = root / 'precision_action_replay.json'; assert not output.exists()
    cpu = json.loads((root / 'cpu_fp32_scene53.json').read_text()); assert cpu['completed']
    native = json.loads((root / 'native_rollouts.json').read_text()); assert native['completed']
    cases = [('cpu_fp32', cpu['episodes'][0]), ('native_fp32', next(row for row in native['episodes'] if row['seed'] == 53))]
    sources = [Path(__file__), Path('experiments/rdt2_sim/paper_camera_worker.py'),
        Path('experiments/rdt2_sim/worker.py'), Path('experiments/rdt2_sim/bridge.py')]
    report = {'completed': False, 'scope': __doc__, 'learned_model_executions': 0, 'npu_executions': 0,
        'source_sha256': {str(path): hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() for path in sources}, 'cases': []}
    with (root / 'precision_action_replay_physics.log').open('w') as log:
        process = subprocess.Popen(['/workspace/workspace/.venv/bin/python', '-m', 'experiments.rdt2_sim.paper_camera_worker'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        for label, original in cases:
            directory = Path(original['video']).parent
            process.stdin.write(json.dumps({'command': 'reset', 'seed': 53, 'label': f'precision_action_replay_{label}'}) + '\n'); process.stdin.flush()
            obs = json.loads(process.stdout.readline()); new_directory = Path(obs['image']).parent
            assert hashlib.file_digest(Path(obs['image']).open('rb'), 'sha256').hexdigest() == hashlib.file_digest((directory / 'observation_000.jpg').open('rb'), 'sha256').hexdigest()
            assert obs['metrics']['initial_state_qpos'] == original['initial_state_qpos']
            identical = []; query = 0
            while not obs['done']:
                values = np.load(directory / f'action_{query:03d}.npz')
                process.stdin.write(json.dumps({'command': 'chunk', 'actions': values['actions'].tolist()}) + '\n'); process.stdin.flush()
                obs = json.loads(process.stdout.readline())
                replayed = np.load(new_directory / f'action_{query:03d}.npz')
                identical.append(bool(np.array_equal(replayed['anchors'], values['anchors'])))
                assert identical[-1]
                query += 1
                assert hashlib.file_digest(Path(obs['image']).open('rb'), 'sha256').hexdigest() == hashlib.file_digest((directory / f'observation_{query:03d}.jpg').open('rb'), 'sha256').hexdigest()
            for key in ['success', 'stable_success', 'steps', 'success_step', 'max_lift_m', 'grasp_steps', 'both_grasp_steps']:
                assert obs['metrics'][key] == original[key], key
            report['cases'].append({'policy_source': label, 'chunks': query,
                'initial_image_and_qpos_match': True, 'all_measured_tcp_anchors_bitwise_match': all(identical),
                'all_rendered_chunk_boundary_images_byte_identical': True, 'task_metrics_match_original': True,
                'stable_success': obs['metrics']['stable_success'], 'maximum_lift_m': obs['metrics']['max_lift_m'],
                'original_directory': str(directory), 'replay_directory': str(new_directory)})
            output.write_text(json.dumps(report, indent=2) + '\n')
        process.stdin.write(json.dumps({'command': 'close'}) + '\n'); process.stdin.flush(); process.stdin.close(); assert process.wait() == 0
    assert all(hashlib.file_digest(Path(path).open('rb'), 'sha256').hexdigest() == digest for path, digest in report['source_sha256'].items())
    report.update(completed=True, all_declared_sources_unchanged=True,
        interpretation='For these two recorded trajectories, policy action differences explain divergent physics; replaying identical actions does not introduce a backend-dependent simulator outcome. This does not identify the responsible learned operator or establish robust task success.')
    output.write_text(json.dumps(report, indent=2) + '\n'); print(json.dumps(report['cases'], indent=2))


if __name__ == '__main__':
    main()
