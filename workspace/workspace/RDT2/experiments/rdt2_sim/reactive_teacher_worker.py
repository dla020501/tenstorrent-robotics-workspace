"""CPU demonstration teacher driven by handle proximity and actual grasps.

The learned policy never receives these privileged variables. Oracle labels are
saved separately from exploratory executed controls. No elapsed-step triggers.
"""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.rdt2_sim.paper_camera_worker import PublishedCameraWorld
from experiments.rdt2_sim.bridge import poses, encode_targets


class ReactiveTeacherWorld(PublishedCameraWorld):
    def __init__(self):
        super().__init__()
        self.root = Path('/data/s2/minseok/rdt2-assets/evidence/cpu_reactive_teacher_20261108/simulation')

    def reset(self, seed, label):
        observation = super().reset(seed, label)
        yaw = Rotation.from_quat(self.obs['pot_quat']).as_euler('xyz')[2]
        nearest = (yaw + np.pi / 2) % np.pi - np.pi / 2
        self.reference_orientations = [pose[:3, :3].copy() for pose in poses(self.env)]
        self.expert_orientations = [Rotation.from_euler('z', nearest).as_matrix() @ rotation
                                    for rotation in self.reference_orientations]
        self.teacher_phase = 0
        self.exploration = np.random.default_rng(20261108 + seed)
        return observation

    def expert_chunk(self):
        anchors = poses(self.env)
        handles = [handle.copy() for handle in self.handles]
        grasps = [bool(self.env._check_grasp(gripper=self.env.robots[arm].gripper,
                       object_geoms=getattr(self.env.pot, f'handle{arm}_geoms'))) for arm in range(2)]
        above = [handle + np.array([0., 0., .08]) for handle in handles]
        rotation_errors = [Rotation.from_matrix(self.expert_orientations[arm] @ anchors[arm][:3, :3].T).magnitude()
                           for arm in range(2)]
        if self.teacher_phase == 0 and max(np.linalg.norm(anchors[arm][:3, 3] - above[arm]) for arm in range(2)) < .02 and max(rotation_errors) < .01:
            self.teacher_phase = 1
        if self.teacher_phase == 1 and max(np.linalg.norm(anchors[arm][:3, 3] - handles[arm]) for arm in range(2)) < .005 and max(rotation_errors) < .01:
            self.teacher_phase = 2
        if self.teacher_phase == 2 and all(grasps) and np.max(np.abs(self.env.sim.data.qvel)) < .05:
            self.teacher_phase = 3
        targets = []; widths = []
        self.exploration_allowed = [self.teacher_phase == 0] * 2
        for arm in range(2):
            target = np.eye(4)
            target[:3, :3] = self.expert_orientations[arm]
            target[:3, 3] = above[arm] if self.teacher_phase == 0 else handles[arm]
            trajectory = np.repeat(target[None], 24, axis=0)
            if self.teacher_phase == 3:
                trajectory = np.repeat(anchors[arm][None], 24, axis=0)
                trajectory[:, 2, 3] += np.arange(1, 25) * .0015
            targets.append(trajectory); widths.append(.088 if self.teacher_phase < 2 else 0.)
        (self.directory / f'teacher_{self.query:03d}.json').write_text(json.dumps({
            'grasps': grasps, 'tcp_positions': [pose[:3, 3].tolist() for pose in anchors],
            'handle_positions': [handle.tolist() for handle in handles], 'target_widths': widths,
            'phase': self.teacher_phase, 'rotation_errors_rad': rotation_errors,
            'maximum_generalized_velocity': float(np.max(np.abs(self.env.sim.data.qvel)))}, indent=2) + '\n')
        return encode_targets(anchors, targets, np.tile(widths, (24, 1)))


def main():
    world = ReactiveTeacherWorld()
    for line in sys.stdin:
        request = json.loads(line)
        if request['command'] == 'reset':
            result = world.reset(request['seed'], request['label'])
        elif request['command'] == 'expert':
            oracle = world.expert_chunk()
            np.save(world.directory / f'oracle_{world.query:03d}.npy', oracle)
            executed = oracle.copy()
            for arm in range(2):
                if world.exploration_allowed[arm]:
                    executed[:, arm * 10:arm * 10 + 3] += world.exploration.normal(0, .004, (1, 3))
            result = world.chunk(executed)
        elif request['command'] == 'close':
            break
        else:
            raise ValueError(request['command'])
        print(json.dumps(result), flush=True)
    if world.video is not None:
        world.video.close()
    world.env.close()


if __name__ == '__main__':
    main()
