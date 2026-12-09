"""Record the snapshot paths and the subset matching the subject areas of the hardware study."""
import concurrent.futures,csv,gzip,json,re,subprocess,tempfile
from pathlib import Path
import requests
root=Path(__file__).resolve().parent
out=Path('/workspace/workspace/outputs/vla7')
cache=root/'generated/github-trees';cache.mkdir(exist_ok=True)
with open(out.parent/'tt_research_readiness/github.csv') as f:repos=list(csv.DictReader(f))
pattern=re.compile(r'(^|[/_.-])(robotics?|lerobot|libero|openvla|smolvla|gr00t|groot|octo|pi0|diffusion.policy|td.mpc2?|dreamer|world.model|reinforcement.learning|stable.baselines|isaac.gym|mujoco|vla)([/_.-]|$)',re.I)
def inspect(repo):
 name=repo['name'];dest=cache/(name+'.json.gz')
 if dest.exists():return
 branch=repo['default_branch'];url='https://api.github.com/repos/tenstorrent/'+name+'/git/trees/'+branch
 r=requests.get(url,params={'recursive':'1'},timeout=40)
 if r.ok and not r.json().get('truncated'):
  j=r.json();paths=[e['path'] for e in j['tree'] if e['type'] in ('blob','commit')]
  row=dict(method='recursive Git Trees API',tree=j['sha'],paths=paths)
 else:
  with tempfile.TemporaryDirectory(dir=cache) as d:
   proc=subprocess.run(['git','clone','--quiet','--depth=1','--bare','--filter=blob:none','--no-tags','--single-branch','--branch',branch,repo['html_url'],d],capture_output=True,text=True,timeout=240)
   if proc.returncode:
    row=dict(error=proc.stderr[-380:],http=r.status_code,paths=[])
   else:
    tree=subprocess.check_output(['git','-C',d,'rev-parse','HEAD^{tree}'],text=True).strip()
    data=subprocess.check_output(['git','-C',d,'ls-tree','-rz','--name-only','HEAD']).decode(errors='replace')
    row=dict(method='git ls-tree',tree=tree,paths=data.rstrip('\0').split('\0') if data else [])
 with gzip.open(dest,'wt') as f:json.dump(row,f)
with concurrent.futures.ThreadPoolExecutor(5) as pool:
 futures={pool.submit(inspect,r):r['name'] for r in repos}
 for f in concurrent.futures.as_completed(futures):
  if f.exception(): print(futures[f],repr(f.exception()),flush=True)
summary={};matches={};paths_all={}
for r in repos:
 name=r['name'];dest=cache/(name+'.json.gz')
 if not dest.exists():summary[name]={'status':'unavailable'};continue
 row=json.load(gzip.open(dest));paths=row.pop('paths')
 summary[name]=dict(**row,files=len(paths),matched_paths=sum(bool(pattern.search(p)) for p in paths))
 matches[name]=[p for p in paths if pattern.search(p)]
 paths_all[name]=paths
for name,data in [('github_paths.json.gz',paths_all),('github_matched_paths.json.gz',matches)]:
 with gzip.open(out/name,'wt') as f:json.dump(data,f,separators=(',',':'))
(out/'github_tree_index.json').write_text(json.dumps(summary,indent=2))
print('completed',len(summary),'trees',sum('tree' in v for v in summary.values()),'paths',sum(len(v) for v in paths_all.values()),flush=True)
