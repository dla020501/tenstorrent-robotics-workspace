"""Join every recorded primary and offline rollout to the original 19-model matrix."""
import collections
import json
import sys
from pathlib import Path
base=Path('/workspace/workspace/outputs/vla-web/dist/data')
videos=json.loads((base/'videos.json').read_text())
study=json.loads((base/'study_results.json').read_text())
covered={}; missing=[]
for m in study['models']:
    for a in m['post_training_rollouts'] or m.get('separate_post_offline_update_common_openvla_spatial_evaluation',[]):
        key=m['model'],a['train'],a['eval']
        options=[v for v in videos if (v['model'],v['train'],v['eval'])==key and v['group']!='보조 평가']
        if not options:missing.append(key);continue
        assert len(options)==1,key
        v=options[0]
        assert (v['success'],v['steps'],v['initial_hash'])==(a['success'],a['steps'],(a.get('initial_observation_sha256') or a['initial_sha256'])),key
        assert v['matched'],key
        covered[key]=v['sha256']
unmeasured=[m['model'] for m in study['models'] if not m['post_training_rollouts'] and not m.get('separate_post_offline_update_common_openvla_spatial_evaluation')]
print(f'{len(covered)}/64 primary and offline records matched on train, eval, outcome, steps, and initial observation hash.')
print('Missing recorded arms:',missing)
print('Closed-loop unmeasured:',unmeasured)
assert len(covered)+len(missing)==64
assert unmeasured==['HumanVLA','Diffusion-VLA','DexVLA']
if '--complete' in sys.argv:
    assert not missing
    assert len(videos)==96
    assert all(v['matched'] for v in videos if v['model']!='Hopper SAC')
    hop=next(v for v in videos if v['model']=='Hopper SAC')
    assert abs(hop['return_value']-70.07310866301329)<1e-10
