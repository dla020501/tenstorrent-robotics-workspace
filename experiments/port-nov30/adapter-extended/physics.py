"""Replay the recorded LIBERO Object controls to measure object position and goal containment."""
import hashlib
import json
from pathlib import Path

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from libero_client import CameraGate, quat2axisangle, LIBERO_DUMMY_ACTION

root = Path(__file__).resolve().parent
suite = benchmark.get_benchmark_dict()['libero_object']()
task = suite.get_task(0)
bddl = Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file
records = {}
for arm in ['initial', 'tt']:
    snapshot = next(row for row in json.loads((root/f'roll-{arm}-3/rows.json').read_text()) if row['index'] == 4)
    actions = np.load(snapshot['action_trace'])
    assert hashlib.sha256(actions.astype('<f4').tobytes()).hexdigest() == snapshot['actions_sha256']
    env = OffScreenRenderEnv(bddl_file_name=str(bddl),camera_heights=256,camera_widths=256)
    np.random.seed(7)
    env.seed(7)
    env.reset()
    gate = CameraGate(True)
    gate.install(env)
    obs = env.set_init_state(suite.get_task_init_states(0)[4])
    for i in range(10):
        gate.on = i == 9
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
    state = np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']].astype('float32')
    cameras = [np.ascontiguousarray(obs[k][::-1,::-1]) for k in ['agentview_image','robot0_eye_in_hand_image']]
    assert hashlib.sha256(b''.join(x.tobytes() for x in [*cameras,state])).hexdigest() == snapshot['initial_observation_sha256']
    obj = env.env.object_states_dict['alphabet_soup_1']
    basket = env.env.object_states_dict['basket_1_contain_region']
    trace = []
    def measure():
        pos = obj.get_geom_state()['pos'].copy()
        goal = basket.get_geom_state()['pos']
        trace.append(dict(xyz_m=pos.tolist(),basket_xy_dist_m=float(np.linalg.norm((pos-goal)[:2])),contained=bool(basket.check_contain(obj))))
    measure()
    for step, action in enumerate(actions,1):
        gate.on = step % 8 == 0
        obs, _, done, _ = env.step(action.tolist())
        measure()
        if done:break
    assert step == snapshot['steps'] and bool(done) == snapshot['success']
    records[arm] = dict(init=4,steps=step,success=bool(done),observations_sha256=snapshot['initial_observation_sha256'],actions_sha256=snapshot['actions_sha256'],max_lift_m=max(r['xyz_m'][2] for r in trace)-trace[0]['xyz_m'][2],final_xy_distance_m=trace[-1]['basket_xy_dist_m'],contained_steps=sum(r['contained'] for r in trace),trace=trace)
    env.close()
(root/'physics-state4.json').write_text(json.dumps(records,indent=2))
print([(a,r['success'],r['max_lift_m'],r['final_xy_distance_m'],r['contained_steps']) for a,r in records.items()])
