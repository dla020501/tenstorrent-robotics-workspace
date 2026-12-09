"""Check both reset digests on a fresh independent environment before using the separate ACT run as a harness control."""
import gymnasium as gym,gym_aloha,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
e=gym.make('gym_aloha/AlohaTransferCube-v0',obs_type='pixels_agent_pos');obs,_=e.reset(seed=0)
phys=e.unwrapped._env.physics
p=hashlib.sha256(phys.data.qpos.tobytes()+phys.data.qvel.tobytes()).hexdigest()
im=hashlib.sha256(obs['pixels']['top'].tobytes()+obs['agent_pos'].tobytes()).hexdigest();e.close()
ctrl_path=root.parent/'tasks/records/act-all.json'
records=json.loads(ctrl_path.read_text())['rollouts']
assert all(im==r['initial_observation_sha256'] for r in records)
for n in ('divla','dexvla'):
    assert all(p==r['init_qpos_qvel_sha256'] for r in json.loads((root/'records'/(n+'-transfer-roll.json')).read_text()))
(root/'records/aloha-harness-control.json').write_text(json.dumps(dict(note='Independent ACT full-policy run in the same seeded gym_aloha simulator; confirmed its image/state hash and our Dex/Di physical qpos/qvel hash on this independent reset.',seed=0,simulation_initial_qpos_qvel=p,initial_top_rgb_and_agent_pos=im,source=str(ctrl_path),source_sha256=hashlib.sha256(ctrl_path.read_bytes()).hexdigest(),act=[dict(train=r['train'],eval=r['eval'],success=r['success'],steps=r['steps'],max_reward=r['max_reward']) for r in records]),indent=2))
