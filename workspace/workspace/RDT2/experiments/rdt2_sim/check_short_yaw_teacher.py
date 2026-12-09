"""CPU-only teacher-control check for the nearest parallel-gripper yaw branch.

Not a learned policy. Tests whether yaw modulo180deg remains a valid teacher
while reducing the initial130-174deg wrist rotations in the original dataset.
"""
from experiments.rdt2_sim.worker import LiftWorld
from experiments.rdt2_sim.bridge import poses
from scipy.spatial.transform import Rotation
import numpy as np
import json
from pathlib import Path


def main():
    root=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108')
    report={'completed':False,'scope':__doc__,'npu_executions':0,'episodes':[],'seeds':[151,157,163],
        'evaluation_seeds_used_for_training':False,'learned_policy_success_claimed':False}
    world=LiftWorld()
    try:
        for seed in report['seeds']:
            obs=world.reset(seed,'short_yaw_teacher_control')
            yaw=Rotation.from_quat(world.obs['pot_quat']).as_euler('xyz')[2]
            nearest=(yaw+np.pi/2)%np.pi-np.pi/2
            rotation=Rotation.from_euler('z',nearest).as_matrix()
            world.expert_orientations=[rotation@p[:3,:3] for p in poses(world.env)]
            while not obs['done']:obs=world.chunk(world.expert_chunk())
            metrics=dict(obs['metrics']);metrics.update(original_yaw_deg=float(np.rad2deg(yaw)),short_yaw_deg=float(np.rad2deg(nearest)))
            report['episodes'].append(metrics)
            (root/'short_yaw_teacher_control.json').write_text(json.dumps(report,indent=2)+'\n')
    finally:
        if world.video is not None:world.video.close()
        world.env.close()
    report['completed']=True;report['successes']=sum(e['success'] for e in report['episodes']);report['stable_successes']=sum(e['stable_success'] for e in report['episodes'])
    (root/'short_yaw_teacher_control.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
