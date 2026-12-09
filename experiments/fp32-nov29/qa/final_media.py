from pathlib import Path
from urllib.parse import unquote
import csv,hashlib,json,zipfile
import subprocess
base=Path('/workspace/workspace/outputs/blackhole-fp32-evidence/dist')
catalog=json.loads((base/'assets.json').read_text())
items=[rec for records in catalog.values() for rec in records]
for rec in items:
    p=base/unquote(rec['url'])
    assert p.is_file() and p.stat().st_size==rec['size'],p
    with p.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    assert digest==rec['sha256'],p
    if p.suffix=='.zip':
        with zipfile.ZipFile(p) as z:assert z.testzip() is None,p
    if rec['kind']=='video':assert rec['frames']>=2 and rec['seconds']>0,p
assert all(p.stat().st_size<25*2**20 for p in base.rglob('*') if p.is_file())
models=json.loads((base/'measurements.json').read_text())
assert sum(sum(x['total'] for x in r['arms']) for r in models)==1288
assert len(list(csv.DictReader((base/'measurements.csv').open(encoding='utf-8-sig'))))==21
assert len(list(csv.DictReader((base/'inventory/huggingface.csv').open(encoding='utf-8-sig'))))==53
assert len(list(csv.DictReader((base/'inventory/github.csv').open(encoding='utf-8-sig'))))==163
act=next(r for r in models if r['slug']=='act')
full=next(x for x in act['extra'] if '별도 전체 ACT' in x.get('label',''))
assert all(v['total']==1 for v in full['arms'])
assert len([v for v in act['videos'] if 'act-full-' in v['name'] and 'release' not in v['name']])==4
for slug in ('groot','octo'):
    r=next(x for x in models if x['slug']==slug)
    assert len([v for v in r['videos'] if 'fp32loss' in v['name']])==4
registry={(e['name'],e['sha256']) for e in items if e['kind']=='video'}
for name in ('groot_fp32loss','octo_fp32loss','smol_full'):
    d=json.loads((base/('data/policies-b/artifacts/'+name+'.json')).read_text())
    for row in d['rollouts']:
        assert (row['clip'],row.get('sha256',row.get('clip_sha256'))) in registry,(name,row['clip'])
print(f"Verified {len(items)} asset hashes, {sum(v['kind']=='video' for v in items)} H.264 assets, {sum(v['url'].endswith('.zip') for v in items)} zip CRCs. Primary matrix 1,288 episodes, plus four complete full-ACT rollouts.")
