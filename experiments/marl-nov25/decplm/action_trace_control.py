"""Reapply each recorded control stream to a fresh CPU PhysX instance with identical initialization.

This controls the simulator without performing an additional policy inference.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from decplm_mujoco.paths import ROOT,OUTPUTS
sys.path.append(str(ROOT/'.venv-physx/lib/python3.12/site-packages'))
from decplm_mujoco.experiments.evaluate_physx_reference import run_episode

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    seed=42102
    result={}
    for source in ['cpu','tt-xla']:
        episode=args.directory/'rollouts'/f'cpu--{source}'/str(seed)
        target=args.directory/'trace-control'/source
        with np.load(episode/'policy_io.npz') as data:
            high=iter(data['actor_outputs'].copy());lower=iter(data['lower_outputs'].copy())
        # A saved high/low motor command pair per 20 ms, from the original actual run.
        params=argparse.Namespace(output=target, seed=seed,command=[0.,0.,0.,.2],no_low_noise=False,
            high_noise='released_finetune',pose_mode='continuous',domain_randomization=True,
            initial_jitter=True,monitor_collisions=True,random_commands=True,move_after=5.,
            scene=OUTPUTS/'reproduction/physx_reference/scene-evaluation-material-v2-2kg.usdc',
            seconds=14.,no_render=True,backend='recorded_action_stream')
        run_episode(params,lambda obs:next(high),lambda obs:next(lower),lambda:{'xla_cpu_fallback_counters':{}},{})
        a=np.load(episode/'state.npz')['qpos'];b=np.load(target/'state.npz')['qpos']
        left=json.loads((episode/'measurements.json').read_text());right=json.loads((target/'measurements.json').read_text())
        deltas={}
        for field in ['box_xy','box_bottom_height','box_quaternion_wxyz','box_linear_velocity_world','box_angular_velocity_world']:
            x=np.array([r[field] for r in left]);y=np.array([r[field] for r in right])
            deltas[field]=float(np.abs(x-y).max())
        result[source]=dict(steps=len(left),all_700_physical_measurement_records_exactly_equal=left==right,
            all_140_saved_joint_state_max_abs=float(np.abs(a-b).max()),field_max_abs=deltas)
    out=dict(seed=seed,training_checkpoint='online-cpu',intervention='Fresh CPU PhysX per stream. No neural inference; force both recorded high-level actions and per-step low-level commands from the CPU or XLA closed loop. Same noise, command, scene and initial jitter.',by_recorded_inference_backend=result)
    (args.directory/'trace-control.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':
    main()
