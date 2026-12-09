"""Feasibility control for the state-triggered demonstration generator, v4."""
import hashlib
import json
import subprocess
from pathlib import Path


def main():
    root = Path('/data/s2/minseok/rdt2-assets/evidence/cpu_reactive_teacher_20261108')
    output = root / 'teacher_preflight.json'
    assert not output.exists()
    paths = [Path('experiments/rdt2_sim') / name for name in [
        'reactive_teacher_worker.py', 'paper_camera_worker.py', 'worker.py', 'bridge.py']]
    hashes = {str(path): hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() for path in paths}
    report = {'completed': False, 'scope': __doc__, 'seeds': [151, 157, 167, 997], 'episodes': [],
              'npu_executions': 0, 'learned_policy_test': False, 'source_sha256': hashes}
    output.write_text(json.dumps(report, indent=2) + '\n')
    with (root / 'teacher_preflight_physics.log').open('w') as log:
        process = subprocess.Popen(['/workspace/workspace/.venv/bin/python', '-m',
                                    'experiments.rdt2_sim.reactive_teacher_worker'], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        for seed in report['seeds']:
            process.stdin.write(json.dumps({'command': 'reset', 'seed': seed, 'label': 'reactive_teacher_preflight_v4'}) + '\n')
            process.stdin.flush(); observation = json.loads(process.stdout.readline())
            while not observation['done']:
                process.stdin.write(json.dumps({'command': 'expert'}) + '\n'); process.stdin.flush()
                observation = json.loads(process.stdout.readline())
            report['episodes'].append(observation['metrics'])
            output.write_text(json.dumps(report, indent=2) + '\n')
            print(seed, observation['metrics']['stable_success'], observation['metrics']['steps'], flush=True)
        process.stdin.write(json.dumps({'command': 'close'}) + '\n'); process.stdin.flush()
        process.stdin.close(); assert process.wait() == 0
    assert all(hashlib.file_digest(Path(path).open('rb'), 'sha256').hexdigest() == digest for path, digest in hashes.items())
    report.update(completed=True, stable_successes=sum(row['stable_success'] for row in report['episodes']),
                  all_declared_sources_unchanged=True)
    output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
