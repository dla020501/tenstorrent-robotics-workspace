"""Replay the successful native and failed CPU trajectories without any model.

This checks that identical model actions reproduce identical physics and
camera bytes, independently of CPU/NPU neural inference timing.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np


def main():
    root=Path('/data/s2/minseok/rdt2-assets/evidence/matched_reactive_training_20261116')
    target=root/'physics_replay_audit.json';assert not target.exists()
    native=json.loads((root/'native_rollouts.json').read_text())
    cpu=json.loads((root/'cpu_rollouts_native_weights.json').read_text())
    sources=[('native',next(row for row in native['episodes'] if row['arm']=='npu250' and row['seed']==53)),
             ('cpu',next(row for row in cpu['episodes'] if row['seed']==53))]
    report={'scope':__doc__,'completed':False,'model_computations':0,'NPU_executions':0,'episodes':[]}
    with (root/'physics_replay_audit_physics.log').open('w') as log:
        world=subprocess.Popen(['/workspace/workspace/.venv/bin/python','-m','experiments.rdt2_sim.paper_camera_worker'],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
        for label,reference in sources:
            original=Path(reference['video']).parent
            world.stdin.write(json.dumps({'command':'reset','seed':53,'label':f'matched250_{label}_action_replay_20261116'})+'\n');world.stdin.flush()
            obs=json.loads(world.stdout.readline());query=0;images=0;anchors=0
            assert obs['metrics']['initial_state_qpos']==reference['initial_state_qpos']
            while True:
                assert hashlib.file_digest(Path(obs['image']).open('rb'),'sha256').hexdigest()==hashlib.file_digest((original/f'observation_{query:03d}.jpg').open('rb'),'sha256').hexdigest()
                images+=1
                if obs['done']:break
                data=np.load(original/f'action_{query:03d}.npz')
                world.stdin.write(json.dumps({'command':'chunk','actions':data['actions'].tolist()})+'\n');world.stdin.flush()
                obs=json.loads(world.stdout.readline())
                replay=np.load(Path(obs['image']).parent/f'action_{query:03d}.npz')
                assert np.array_equal(replay['anchors'],data['anchors'])
                assert np.array_equal(replay['actions'],data['actions']);anchors+=1;query+=1
            assert obs['metrics']['stable_success']==reference['stable_success']
            assert obs['metrics']['max_lift_m']==reference['max_lift_m']
            assert obs['steps']==reference['steps']
            report['episodes'].append({'source_inference_device':label,'same_action_chunks_and_TCP_anchors':anchors,
                'byte_identical_observation_JPEGs':images,'stable_success':obs['metrics']['stable_success'],
                'max_lift_m':obs['metrics']['max_lift_m'],'steps':obs['steps']})
            target.write_text(json.dumps(report,indent=2)+'\n')
        world.stdin.write(json.dumps({'command':'close'})+'\n');world.stdin.flush();world.stdin.close();assert world.wait()==0
    report.update(completed=True,all_saved_actions_and_anchors_bitwise_equal=True,
        all_observation_JPEGs_byte_identical=True,both_success_and_failure_reproduced=True)
    target.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
