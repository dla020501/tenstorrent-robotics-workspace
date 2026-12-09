"""Run a single 14 s, two-robot closed-loop PhysX rollout with the requested weights."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from decplm_mujoco.paths import ROOT, OUTPUTS, HIGH_CHECKPOINT, LOW_EXPORTED

# Preserve the runtime's Torch/Numpy and then load the isolated PhysX SDK.
sys.path.append(str(ROOT / '.venv-physx/lib/python3.12/site-packages'))
from decplm_mujoco.backend import Backend
from decplm_mujoco.policy import load_policy, load_locomotion
from decplm_mujoco.experiments.evaluate_physx_reference import run_episode
from decplm_mujoco.report import atomic_json


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=HIGH_CHECKPOINT)
    parser.add_argument('--training-arm', required=True, choices=['author', 'cpu', 'tt-xla'])
    parser.add_argument('--backend', required=True, choices=['cpu', 'tt-xla'])
    parser.add_argument('--device-id', type=int, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    backend = Backend(args.backend, args.device_id)
    policy = backend.prepare(load_policy(args.checkpoint))
    lower = backend.prepare(load_locomotion())
    devices = {name:str(p.device) for name,p in policy.actor.named_parameters()}
    scene = OUTPUTS / 'reproduction/physx_reference/scene-evaluation-material-v2-2kg.usdc'
    try:
        for seed in args.seeds:
            directory = args.output / f'{args.training_arm}--{args.backend}' / str(seed)
            params = argparse.Namespace(seed=seed, output=directory, command=[0.,0.,0.,.2],
                no_low_noise=False, scene=scene, high_noise='released_finetune', pose_mode='continuous',
                domain_randomization=True, initial_jitter=True, monitor_collisions=True, random_commands=True,
                move_after=5., seconds=14., no_render=True, backend=args.backend)
            result = run_episode(params,
                lambda x:backend.predict(policy.actor, torch.from_numpy(x)).numpy(),
                lambda x:backend.predict(lower, torch.from_numpy(x)).numpy(),
                backend.statistics, devices)
            data = np.load(directory / 'policy_io.npz')
            initial = np.ascontiguousarray(data['actor_inputs'][0], dtype='<f4')
            result.update(policy=args.training_arm, policy_checkpoint_sha256=sha(args.checkpoint),
                          frozen_locomotion_sha256=sha(LOW_EXPORTED), training_performed=False,
                          history='author checkpoint' if args.training_arm=='author' else 'four online PhysX PPO iterations from author weights and Adam state; this invocation evaluates frozen weights',
                          initial_actor_observation_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
                          initial_actor_sha_representation='C-order float32 little endian, two physical agents, 52 channels')
            atomic_json(directory / 'result.json', result)
    finally:
        backend.close()


if __name__ == '__main__':
    main()
