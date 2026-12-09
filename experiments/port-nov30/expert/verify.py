from pathlib import Path
import hashlib,json,zipfile
D=Path(__file__).parent;P=D/'public'
s=json.loads((P/'expert-summary.json').read_text())
assert set(s['two_updates'])=={'octo','groot','smol','dream'}
e=s['extended_octo']
assert len(e['paired_rollouts'])==len(e['paired_rollouts_cpu'])==3
assert len(e['npu_trained_evaluated_object_physics'])==3
for col in ['paired_rollouts','paired_rollouts_cpu']:
 assert sorted(set(r['init'] for r in e[col]))==[0,1,2]
for k,v in e['by_backend'].items():
 assert set(v['curve'])=={'0','2','8','32','64','128'}
 assert v['changed_parameters']==6168
assert e['by_backend']['tt']['fallback']==[] and e['by_backend']['tt']['device_fds']==['/dev/tenstorrent/29']
assert len(e['initial0_task_physics']['rows'])==2
for item in json.loads((P/'manifest.json').read_text())['files']:
 f=P/item['name'];assert hashlib.sha256(f.read_bytes()).hexdigest()==item['sha256']
with zipfile.ZipFile(P/'expert-replay.zip') as z:
 assert z.testzip() is None and z.read('expert-summary.json')==(P/'expert-summary.json').read_bytes()
for n in ['octo-two-clips.json','octo-cpu-clips.json']:
 d=json.loads((P/n).read_text());assert len(d['rows'])==2 and d['rows'][0]['initial_sha256']==d['rows'][1]['initial_sha256']
 assert all((P/r['file']).stat().st_size>0 for r in d['rows'])
print('Verified all four fresh holdouts, three initial states on each evaluator, clip metadata + hashes, and replay ZIP')
