"""Compare independent fresh simulator resets with the initial image-and-position digest in the archived episodes."""
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import gym_pusht

expected = json.loads(Path('/workspace/workspace/outputs/vla7/diffusion.json').read_text())['rollouts'][0]['initial_observation_sha256']
e = gym.make('gym_pusht/PushT-v0', obs_type='pixels_agent_pos')
rows = []
for seed in (0, 42):
    obs, _ = e.reset(seed=seed)
    sha = hashlib.sha256(obs['pixels'].tobytes()+obs['agent_pos'].tobytes()).hexdigest()
    rows.append({'seed':seed, 'initial_sha256':sha, 'archived_initial_sha256':expected, 'matches_archive':sha==expected})
e.close()
print(json.dumps(rows, indent=2))
