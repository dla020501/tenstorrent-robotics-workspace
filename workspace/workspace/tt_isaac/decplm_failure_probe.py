"""Replay one original control from a real checkpoint and record native evidence.

Diagnostic only: never continues a terminated episode, disables a termination,
changes actions, or supplies CPU forces to the physical world.
"""
import argparse
import os
import time

import numpy as np

from .storage import DATA, now, write_json, read_json


def run(identifier,checkpoint_path=None):
    os.environ['TT_VISIBLE_DEVICES'] = '0'
    from .decplm_env import DecplmNpuEnv
    from .decplm_checkpoint import load, restore
    from .decplm_task_metrics import payload_metrics
    from .decplm_rsl import native_physics_only, per_agent_termination
    root = DATA/'decplm'
    source_checkpoint=checkpoint_path or root/'rollouts'/identifier/'checkpoint.npz'
    metadata, values = load(source_checkpoint, root,
                            velocity_limits=os.environ.get('TT_ISAAC_JOINT_SPEED_LIMITS') == '1')
    if metadata['source_run']!=identifier:raise ValueError('Diagnostic checkpoint must belong to the actual named native run')
    directory = root/'failure-probe'/identifier
    directory.mkdir(parents=True, exist_ok=True)
    report = {'state': 'running', 'source_run': identifier, 'source_control': metadata['control'],
              'task_success': False, 'pid': os.getpid(), 'steps': [], 'started_at': now(),
              'scope': 'One original-policy control from an actual NPU checkpoint; native diagnostic arrays only; no CPU physics or success credit'}
    report['checkpoint_source']=str(source_checkpoint)
    path = directory/'native.json'
    write_json(path, report)
    env = None
    started = time.perf_counter()
    try:
        env = DecplmNpuEnv(seed=42, training=False, low_noise=False, command=(0, 0, 0, .2))
        restore(env, metadata, values)
        world = env.world
        actual_step = world.step
        def host(tensor):
            return world.ttnn.to_torch(tensor).numpy().copy()
        def observed_step():
            before = world.read(('qpos', 'qvel', 'time'))
            result = actual_step()
            data = world.read(('qpos', 'qvel', 'qacc', 'qfrc_constraint', 'qfrc_actuator', 'ctrl', 'qM',
                               'qfrc_smooth', 'qacc_smooth', 'geom_xpos', 'geom_xmat',
                               'contact.dist', 'contact.pos', 'contact.frame', 'efc_force'))
            data.update({'before.'+key: value for key, value in before.items()})
            data.update({'newton.input.'+str(i): host(tensor) for i, tensor in enumerate(world.newton.input_slots)})
            data.update({'newton.output.'+str(i): host(tensor) for i, tensor in enumerate(world.newton.output_slots)})
            for group in result['active_groups']:
                data.update({f'contact.{group}.{i}': host(tensor) for i, tensor in enumerate(world.collisions[group].output_slots)})
            number = len(report['steps'])
            filename = f'step-{number}.npz'
            np.savez(directory/filename, **data)
            forces = data['efc_force'][env.contact_limit_rows:].reshape(-1, 3)
            world_forces = np.einsum('nij,ni->nj', data['contact.frame'], forces)
            pairs = []
            for first, second in np.unique(np.sort(env.contact_body, axis=1), axis=0):
                mask = ((env.contact_body[:, 0] == first) & (env.contact_body[:, 1] == second)) | ((env.contact_body[:, 0] == second) & (env.contact_body[:, 1] == first))
                sign = np.where(env.contact_body[:, 1] == first, 1., -1.)
                magnitude = float(np.linalg.norm((world_forces[mask]*sign[mask, None]).sum(axis=0)))
                if magnitude >= .1:
                    pairs.append({'bodies': [env.body_names[first], env.body_names[second]],
                                  'force_newtons': magnitude, 'minimum_distance_m': float(data['contact.dist'][mask].min())})
            item = {**result, 'file': filename, 'active_body_pairs': pairs,
                    'newton_final_cost': float(data['newton.output.4']),
                    'newton_final_gradient_norm': float(data['newton.output.5'])}
            report['steps'].append(item)
            write_json(path, report)
            print('PHYSICS_DIAGNOSTIC', item, flush=True)
            return result
        world.step = observed_step
        with native_physics_only():
            actor, critic, reward, terminated, truncated, info = env.policy_step()
        np.savez(directory/'final-state.npz', qpos=env.data[0].qpos, qvel=env.data[0].qvel)
        report.update(state='recorded', terminated=bool(terminated[0]), truncated=bool(truncated[0]),
                      per_agent_termination=per_agent_termination(env).tolist(),
                      self_collision_history=np.asarray(env.self_collision_history[0]).tolist(),
                      final_geometry=payload_metrics(env), runtime=world.runtime_metadata())
    except BaseException as error:
        report.update(state='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        report.update(updated_at=now(), wall_seconds=time.perf_counter()-started)
        write_json(path, report)
        if env is not None:
            env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--checkpoint',type=__import__('pathlib').Path,help='A preserved complete native checkpoint; diagnostic replay only')
    args = parser.parse_args()
    import re
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', args.run):
        parser.error('Invalid checkpoint ID')
    run(args.run,args.checkpoint)
