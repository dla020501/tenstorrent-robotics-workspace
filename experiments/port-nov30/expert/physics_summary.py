"""Summarize the actual LIBERO goal-region contact and containment and verify replay identity."""
from pathlib import Path
import json,numpy as np
D=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text())
f=D/'results/octo-gain-physics.json'
if f.exists():
 trace=load(f)['rollouts'];r0=load(D/'results/octo-gain-extendedcpu.json')['rollouts'][:2]
 rows=[]
 for i,arm in enumerate(trace):
  assert arm['initial_sha256']==r0[i]['initial_sha256'] and arm['applied_actions_sha256']==r0[i]['applied_actions_sha256'] and arm['steps']==r0[i]['steps']
  frames=load(D/'results'/f'physics-octo-physics-{i}.json')
  assert len(frames)==arm['steps']+1;assert arm['success']==bool(frames[-1]['contact'] and frames[-1]['contained'])
  heights=np.array([t['object_m'][2] for t in frames]);s0=frames[0];final=frames[-1];xy=np.array([v['object_basket_xy_m'] for v in frames]);separation=np.array([np.linalg.norm(np.array(v['object_m'])-v['gripper_m']) for v in frames])
  rows.append({**arm,'peak_object_height_relative_to_start_m':float(heights.max()-heights[0]),'final_object_height_relative_to_start_m':float(heights[-1]-heights[0]),'initial_object_to_basket_xy_m':s0['object_basket_xy_m'],'final_object_to_basket_xy_m':final['object_basket_xy_m'],'min_object_to_basket_xy_m':float(xy.min()),'min_object_to_gripper_m':float(separation.min()),'goal_contact_steps':sum(t['contact'] for t in frames),'goal_contained_steps':sum(t['contained'] for t in frames),'terminal_contact':final['contact'],'terminal_contained':final['contained']})
 out={'task_goal':'In(alphabet_soup_1,basket_1_contain_region) = contact AND contained. State sampled read-only every control step, body and site geometric centers. Hashes of applied actions and starts matched the filmed uninstrumented runs.', 'rows':rows}
 (D/'results/octo-physics-summary.json').write_text(json.dumps(out,indent=2))
 print(rows)
