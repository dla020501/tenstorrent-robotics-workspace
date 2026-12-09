"""Posthoc comparison of teacher and learned CPU trajectories in the same scene.

Reads recorded actions and measured TCP anchors; does not execute a policy or
change model selection. Statistics cover chunk boundaries, not every control step.
"""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.rdt2_sim.bridge import decode_chunk


def main():
    root = Path('/data/s2/minseok/rdt2-assets/evidence/cpu_reactive_teacher_20261108')
    teacher = root / 'simulation/reactive_demonstrations/seed_1002'
    learned = Path('/data/s2/minseok/rdt2-assets/evidence/paper_cpu_20261108/simulation/reactive_cpu_trained_step250_step250_threads16_training_scene/seed_1002')
    first = np.load(teacher / 'action_000.npz')
    targets = decode_chunk(first['anchors'], np.load(teacher / 'oracle_000.npy'))
    rotations = [target[0, :3, :3] for target in targets]
    handles = np.array(json.loads((teacher / 'teacher_000.json').read_text())['handle_positions'])
    report = {'scope': __doc__, 'scene_seed': 1002, 'posthoc': True,
              'used_for_model_selection': False, 'neural_policy_cpu_updates': 250,
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'series': {}, 'npu_executions': 0, 'cuda_executions': 0}
    for label, directory in [('teacher', teacher), ('CPU-trained RDT2', learned)]:
        rows = []
        for path in sorted(directory.glob('action_*.npz')):
            values = np.load(path); anchors = values['anchors']; actions = values['actions']
            rows.append({'control_frame': int(path.stem.split('_')[1]) * 24,
                'measured_tcp_to_fixed_initial_handles_m': np.linalg.norm(anchors[:, :3, 3] - handles, axis=1).tolist(),
                'measured_rotation_error_rad': [float(Rotation.from_matrix(rotations[arm] @ anchors[arm, :3, :3].T).magnitude()) for arm in range(2)],
                'measured_tcp_height_above_fixed_initial_handles_m': (anchors[:, 2, 3] - handles[:, 2]).tolist(),
                'mean_commanded_width_m': actions[:, [9, 19]].mean(axis=0).tolist()})
        report['series'][label] = rows
    figure, axes = plt.subplots(2, 2, figsize=(10, 6), layout='constrained')
    for (label, rows), color in zip(report['series'].items(), ['#33765c', '#a64f34']):
        frames = [row['control_frame'] for row in rows]
        axes[0, 0].plot(frames, [max(row['measured_tcp_to_fixed_initial_handles_m']) * 100 for row in rows], label=label, color=color)
        axes[0, 1].plot(frames, [np.rad2deg(max(row['measured_rotation_error_rad'])) for row in rows], label=label, color=color)
        axes[1, 0].plot(frames, [np.mean(row['mean_commanded_width_m']) * 1000 for row in rows], label=label, color=color)
        axes[1, 1].plot(frames, [np.mean(row['measured_tcp_height_above_fixed_initial_handles_m']) * 100 for row in rows], label=label, color=color)
    for axis, title, unit in zip(axes.flat,
            ['TCP distance to fixed initial handles (worse arm)', 'Orientation error to teacher target (worse arm)',
             'Commanded gripper width (mean of arms)', 'TCP height above initial handles (mean of arms)'],
            ['cm', 'degrees', 'mm', 'cm']):
        axis.set_title(title, fontsize=10); axis.set_xlabel('Control frame'); axis.set_ylabel(unit)
        axis.grid(alpha=.2); axis.legend(fontsize=8)
    figure.suptitle('Same training scene 1002 | chunk-boundary measured poses / commanded widths', fontsize=12)
    figure.savefig(root / 'teacher_vs_cpu250_trajectory.png', dpi=170); plt.close(figure)
    report['summary'] = {}
    for label, rows in report['series'].items():
        report['summary'][label] = {
            'minimum_worse_arm_tcp_distance_to_initial_handles_m': min(max(row['measured_tcp_to_fixed_initial_handles_m']) for row in rows),
            'minimum_worse_arm_orientation_error_rad': min(max(row['measured_rotation_error_rad']) for row in rows),
            'last_measured_rotation_error_rad': rows[-1]['measured_rotation_error_rad'],
            'last_mean_commanded_widths_m': rows[-1]['mean_commanded_width_m']}
    report['limitations'] = ['One training scene and one intermediate checkpoint only',
        'Distance reference is fixed initial handles; after successful teacher lift these handles move',
        'Targets are commanded widths; actual gripper separation is not recorded here',
        'Teacher phase/geometry are not inputs to the learned policy', 'No causal claim about why the model failed']
    (root / 'teacher_vs_cpu250_trajectory.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
