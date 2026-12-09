import csv
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path
from html.parser import HTMLParser
from paired import summarize

root=Path('/workspace/workspace/outputs/vla-web')
pub=root/'dist'
study=Path('/data/s2/minseok/marl-nov27')
r,d=json.loads((pub/'data/marl.json').read_text())
data=json.loads((root/'marl/records.json').read_text())
assert data[0]==r and data[1]==d
e=[a for a in r['episodes'] if a.get('archive')=='mapush-adam27.zip']
summary=r['resident_ppo']
assert summarize(e)==summary['paired']
assert summary['recorded_episodes']==len(e)
with zipfile.ZipFile(pub/'data'/r['primary_archive']) as z:
    assert z.testzip() is None
    manifest={path:digest for digest,path in [line.split('  ',1) for line in z.read('SHA256SUMS').decode().splitlines()]}
    assert set(manifest)==set(z.namelist())-{'SHA256SUMS'}
    assert all(hashlib.sha256(z.read(path)).hexdigest()==digest for path,digest in manifest.items())
    for arm in r['arms']:
        train,ev=arm['train'],arm['eval']
        raw_name='author-'+{'cpu':'cpu','tt':'xla'}[train]+'-trained-'+{'cpu':'cpu','tt':'xla'}[ev]+'-seed0.json'
        original=json.loads((study/'mid/author_runs'/raw_name).read_text())
        assert original['count']==sum(row['success'] for row in original['rows'])
        assert arm['value']==str(original['count'])+'/300'
        exported=list(csv.DictReader(io.StringIO(z.read(f'adam27/rollouts/mid300-{train}-{ev}.csv').decode('utf-8-sig'))))
        assert len(exported)==len(original['rows'])==300
        for a,b in zip(exported,original['rows']):
            assert (a['initial_sha256'],int(a['steps']),a['success'],float(a['final_distance_m']))==(b['initial_sha256'],b['steps'],str(b['success']),b['distance_m'])
    for a in e:
        if a.get('movie'):
            assert a['ref'] in manifest and all(c in manifest for c in a['video_code'])
    assert json.loads(z.read('adam27/summary.json'))==summary
with (pub/'data/marl-episodes.csv').open(encoding='utf-8-sig') as handle:
    exported=[a for a in csv.DictReader(handle) if a['measurement'].startswith('mapush-adam27.zip#')]
    assert len(exported)==len(e)
    assert sum(bool(a['video']) for a in exported)==summary['filmed']
with (pub/'data/atlas-results.csv').open(encoding='utf-8-sig') as handle:
    rows=list(csv.DictReader(handle))
    mr=next(row for row in rows if row['model']=='MAPush')
    assert len(rows)==21 and mr['raw_file']=='data/'+r['primary_archive']
    for a in r['arms']:assert mr[a['train']+'_train_'+a['eval']+'_eval'].startswith(a['value']+' ·')
compare=(pub/'compare.html').read_text()
pairs=json.loads(re.search(r'<script id="pair-data" type="application/json">(.*?)</script>',compare).group(1))
all_video={v['id']:v for v in json.loads((pub/'data/videos.json').read_text())}
for p in pairs:
    a,b=[all_video[p[k]['id']] for k in ('cpu','tt')]
    assert a['train']==b['train'] and a['initial_hash']==b['initial_hash']
newpairs=[p for p in pairs if p['cpu']['id'].startswith('mapush-adam27-')]
assert newpairs and len([v for v in all_video.values() if v['id'].startswith('mapush-adam27-')])==summary['filmed']
for sitepage in ['index.html','models/mapush.html','report.html','limits.html']:
    assert 'Adam' in (pub/sitepage).read_text()
print('Verified',len(e),'new scored episodes,',summary['filmed'],'real recordings,',len(newpairs),'same-weight video pairs,',len(pairs),'pairs total.')
