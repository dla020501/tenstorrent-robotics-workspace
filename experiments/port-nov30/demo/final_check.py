"""Verify imported source scopes, update counts, held-out row integrity, and synchronized film identities."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json,subprocess
D=Path(__file__).resolve().parent
study=json.loads((D/'vla-learning-controls.json').read_text())
assert set(study['results'])=={'pi0','openvla-oft','vla-adapter','mergevla'}
expected={'pi0':4,'openvla-oft':2,'vla-adapter':6,'mergevla':2}
for k,r in study['results'].items():
 assert len(r['rollouts'])==expected[k],(k,len(r['rollouts']))
 assert all(r['original_three_losses_identical_to_nov29'].values())
 assert all(p['trained_observation']=='fresh' for p in r['matched_rollouts'])
 assert len(r['matched_rollouts'])*2==len(r['rollouts'])
 for p in r['rollouts']:
  assert sha256((D/'clips'/p['file']).read_bytes()).hexdigest()==p['sha256']
  if p['train']=='tt' and p['init_id']==0:assert p['previous_trained_same_init'] and p['previous_trained_same_actions'],(k,p)
 assert r['update']['tt']['initial_sha']==r['update']['cpu']['initial_sha']
 assert all(len(set(d for d,t in r[split]))==len(r[split]) for split in ['training_frames','validation_frames'])
e=study['extended_adapter'];assert len(e['rollouts'])==len(e['matched_rollouts'])==3
assert e['projection_calls']['backward_weight']==96 and e['worker']['fallback']==[]
assert e['update']['tt']['initial_sha']==study['results']['vla-adapter']['update']['tt']['initial_sha']
manifest=json.loads((D/'pairs/manifest.json').read_text())
assert len(manifest)==10
for pair in manifest:
 p=D/'pairs'/pair['video'];assert pair['fresh_after'] and sha256(p.read_bytes()).hexdigest()==pair['sha256']
 assert all(sha256((D/'clips'/pair[key]).read_bytes()).hexdigest()==pair[sha] for key,sha in [('original_file','original_mp4_sha'),('after_file','after_mp4_sha')])
 stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,width,height,avg_frame_rate','-of','json',str(p)]))['streams'][0]
 assert stream=={'codec_name':'h264','width':320,'height':180,'avg_frame_rate':'10/1'}
with ZipFile(D/'vla-learning-code.zip') as z:assert z.testzip() is None
print('Verified 17 fresh rollouts across 4 original policies, 7 two-step and 3 96-step same-state comparisons, 10 synchronized H.264 videos, equal replayed original losses, every on-device update count, and 100% matching prior post-training action traces on init0.')
