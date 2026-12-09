from pathlib import Path
import json,shutil,hashlib,subprocess
d=Path(__file__).parent;r=d/'policies/results';dist=Path('/workspace/workspace/outputs/blackhole-vla-training-public/dist')
pair=json.loads((r/'octo-rollout-pair.json').read_text())
rows={}
for n in ['cpu','port']:
 q=json.loads((r/('octo-rollout-'+n+'.json')).read_text());p=d/'policies'/q['video'];assert hashlib.sha256(p.read_bytes()).hexdigest()==q['video_sha256']
 dst=dist/'clips/native'/('octo-'+n+'.mp4');shutil.copyfile(p,dst);q['public_video']='clips/native/'+dst.name;rows[n]=q
pair['arms']=rows
(dist/'data/native/octo-episodes.json').write_text(json.dumps(pair,indent=2))
print([(k,v['success'],v['steps'],v['policy_calls']) for k,v in rows.items()])
