"""Audit the completed same-weight CPU4/16-thread episode on seed151."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    root = Path('/data/s2/minseok/rdt2-assets/evidence/cpu_training_20261108')
    old = json.loads((root / 'cpu_trained_step250_threads4_rollout.json').read_text())
    new = json.loads((root / 'cpu_trained_step250_rollout.json').read_text())
    assert old['completed'] and new['completed'] and old['weights_sha256'] == new['weights_sha256']
    assert len(old['episodes']) == len(new['episodes']) == 1
    assert old['episodes'][0]['initial_state_qpos'] == new['episodes'][0]['initial_state_qpos']
    assert len(old['policy_queries']) == len(new['policy_queries']) == 25
    rows = []
    for before, after in zip(old['policy_queries'], new['policy_queries']):
        assert before['seed'] == after['seed'] == 151 and before['query'] == after['query']
        a, b = Path(before['image']), Path(after['image'])
        assert hashlib.sha256(a.read_bytes()).hexdigest() == hashlib.sha256(b.read_bytes()).hexdigest()
        index = before['query']
        first = np.load(a.parent / f'action_{index:03d}.npz')['actions']
        second = np.load(b.parent / f'action_{index:03d}.npz')['actions']
        assert np.array_equal(first, second)
        rows.append({'seed': 151, 'query': index, 'same_jpeg': True, 'actions_bitwise_equal': True,
                     'action_array_sha256': hashlib.sha256(first.tobytes()).hexdigest()})
    report = {'passed': True, 'scope': __doc__, 'npu_executions': 0, 'cuda_executions': 0,
              'completed_chunks_compared': 25, 'full_episode_completed_both': True,
              'all_compared_images_and_actions_bitwise_equal': True, 'records': rows,
              'limitation': 'This one seed151 episode does not establish every CPU thread-count/input combination',
              'audit_source_sha256': hashlib.file_digest(Path(__file__).open('rb'), 'sha256').hexdigest()}
    (root / 'threads4_vs16_action_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Passed:all25 policy inputs/actions bitwise identical,4vs16CPU threads,one full seed151 episode')


if __name__ == '__main__':
    main()
