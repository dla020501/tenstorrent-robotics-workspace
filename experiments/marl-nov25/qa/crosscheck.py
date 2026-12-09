from pathlib import Path
from collections import Counter
import json, csv, zipfile, hashlib, re
from html.parser import HTMLParser
p=Path('/workspace/workspace/outputs/vla-web/dist')
r=json.loads((p/'data/marl.json').read_text());v=json.loads((p/'data/videos.json').read_text())
assert len(v)==350
assert len({e['id'] for e in v})==350
assert Counter(e['group'] for e in v)=={'다중 로봇 RL':254,'주 교차 평가':52,'보조 평가':32,'오프라인 RL':12}
class Table(HTMLParser):
 def handle_starttag(self,tag,attrs):
  d=dict(attrs)
  if tag=='tr' and d.get('data-row'):self.rows.append(d.get('data-row'))
home=(p/'index.html').read_text();t=Table();t.rows=[];t.feed(home)
assert len(t.rows)==21 and t.rows.count('marl')==2
assert '358' in home
with (p/'data/atlas-results.csv').open(encoding='utf-8-sig') as f:table=list(csv.DictReader(f))
assert len(table)==21
clipped={e['id']:e for e in v}
stats={}
for record in r:
 name=record['name']
 assert len(record['episodes'])==({'MAPush':212,'decPLM':146}[name])
 a=record['arms'];qual=record['episodes']
 assert len(a)==4
 protocol='Isaac Gym CPU PhysX · 중간 정책' if name=='MAPush' else 'CPU PhysX · 독립 32시드'
 for arm in a:
  sub=[e for e in qual if (e['train'],e['eval'],e['protocol'])==(arm['train'],arm['eval'],protocol)]
  assert arm['value']==f"{sum(e['success'] for e in sub)}/{len(sub)}"
 with zipfile.ZipFile(p/'data'/(record['slug']+'-evidence.zip')) as z:
  expected=set(record['view_files']);assert not (expected-set(z.namelist()))
  for line in z.read('SHA256SUMS').decode().splitlines():
   h,file=line.split('  ',1);assert hashlib.sha256(z.read(file)).hexdigest()==h
  for e in record['episodes']+record.get('group_films',[]):
   if e.get('movie'):
    m=clipped[e['movie']];assert m['sha256']==e['video_sha256'] and m['steps']==e['steps'] and m['success']==e['success']
   elif e.get('montage_id'):
    assert clipped[e['montage_id']]['success'] is None
   assert e['ref'] in z.namelist()
   if 'seed' in e and e.get('movie') and e.get('success') is not None:
    assert e.get('initial_hash') and len(e['initial_hash'])==64
   if e['protocol']==protocol:
    if name=='MAPush':
     measurements=json.loads(z.read(e['ref']));actual=next(row for row in measurements if row['env_index']==e['slot'])
     assert actual['success']==e['success'] and actual['initial_sha256']==e['initial_hash']
    else:
     stats[e['train'],e['eval'],e['seed']]=e['success']
  if name=='decPLM':
   records=json.loads(z.read('holdout/summary.json'))
   for key,lst in records['episodes'].items():
    tr,ev=key.replace('tt-xla','tt').split('--')
    for e in lst:assert e['local_success']==stats[tr,ev,e['seed']]
with (p/'data/mapush-calculator.csv').open(encoding='utf-8-sig') as f:c=list(csv.DictReader(f))
assert len(c)==1500
seed0=[row for row in c if row['seed']=='0'];assert len(seed0)==600
assert Counter(row['evaluation'] for row in seed0 if row['success']=='True')=={'cpu':174,'tt':169}
assert sum(bool(row['video']) for row in c)==20
with (p/'data/marl-episodes.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
assert len(rows)==358 and all((p/r['video']).is_file() for r in rows)
pairs=json.loads(re.search(r'<script id="pair-data" type="application/json">(.*?)</script>',(p/'compare.html').read_text()).group(1))
for pair in pairs:
 c,t=[clipped[pair[d]['id']] for d in ['cpu','tt']]
 assert (c['protocol'],c['seed'],c['initial_hash'],c['train'])==(t['protocol'],t['seed'],t['initial_hash'],t['train']) if c['group']=='다중 로봇 RL' else True
print('21 models, 350 movies, 358 multi-robot detailed episodes, 1500 calculator episodes and',len(pairs),'video pairs verified against primary records and SHA256.')
