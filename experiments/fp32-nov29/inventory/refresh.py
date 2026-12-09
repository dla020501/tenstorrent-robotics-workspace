"""Refresh public org/profile metadata, pinned trees, and the Hugging Face source scan."""
import csv, gzip, hashlib, html, io, json, re, subprocess, tempfile, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import threading
out=Path(__file__).resolve().parent
archive=zipfile.ZipFile('/workspace/workspace/outputs/vla7/evidence.zip')
def prior(name):
    src=archive.read('inventory/'+name)
    return json.loads(gzip.decompress(src) if name.endswith('.gz') else src)
def gzwrite(name,obj):
    (out/name).write_bytes(gzip.compress(json.dumps(obj,ensure_ascii=False,separators=(',',':')).encode(),mtime=0))
def read_csv(name):return list(csv.DictReader(io.StringIO(archive.read('inventory/'+name).decode('utf-8-sig'))))
sessions=threading.local()
def get(url):
    if not hasattr(sessions,'http'):
        sessions.http=requests.Session();sessions.http.mount('https://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=.6,status_forcelist=(429,500,502,503,504))))
    r=sessions.http.get(url,timeout=45);r.raise_for_status();return r
def pages(url):
    items=[]
    while url:
        r=get(url);items+=r.json();url=r.links.get('next',{}).get('url')
    return items
old_gh={x['name']:x for x in read_csv('github.csv')}
idx=prior('github_tree_index.json');paths=prior('github_paths.json.gz')
old_trees={x['repo']:x for x in prior('hf_trees.json.gz')}
scan=prior('hf_scan.json.gz')
gh=pages('https://api.github.com/orgs/tenstorrent/repos?type=public&per_page=100')
pattern=re.compile(r'robot|rollout|(?:^|/)rl(?:[/_.-]|$)|reinforcement|autograd|optimizers?|backward|diffusion.policy|openvla|lerobot|smolvla|world.model|mapush|decplm',re.I)
def github(g):
    name=g['name'];branch=g['default_branch'];old=old_gh.get(name,{})
    cached=name in paths and old.get('pushed_at')==g['pushed_at'] and old.get('default_branch')==branch
    if cached:
        files=paths[name];tree=idx[name].get('tree');method='unchanged since 11-24'
    else:
        base=g['html_url'];url=g['url']+'/git/trees/'+quote(branch,safe='')+'?recursive=1'
        try:
            tree_result=get(url).json()
            if tree_result.get('truncated'):raise ValueError('recursive tree truncated')
            files=[e['path'] for e in tree_result['tree'] if e['type']=='blob'];tree=tree_result['sha'];method='recursive Git Trees API'
        except (ValueError,requests.RequestException):
            with tempfile.TemporaryDirectory(dir=out) as work:
                subprocess.run(['git','clone','--quiet','--depth','1','--single-branch','--filter=blob:none','--no-checkout','--branch',branch,base+'.git',work],check=True,timeout=600)
                files=subprocess.check_output(['git','-C',work,'ls-tree','-r','--name-only','-z','HEAD']).decode(errors='replace').rstrip('\0').split('\0')
                tree=subprocess.check_output(['git','-C',work,'rev-parse','HEAD^{tree}'],text=True).strip();method='shallow Git tree'
    readme=next((v for v in files if '/' not in v and v.lower() in ('readme.md','readme','readme.rst','readme.adoc','readme.txt')),'')
    row={k:g.get(k) for k in ['name','html_url','description','default_branch','pushed_at','archived','fork','language']}
    row.update(tree=tree,files=len(files),relevant_paths=sum(bool(pattern.search(p)) for p in files),method=method,readme=g['html_url']+'/blob/'+quote(branch,safe='')+'/'+quote(readme) if readme else '')
    return row,files
hf={s:pages('https://huggingface.co/api/'+s+'?author=changh95&full=true&limit=1000') for s in ('models','datasets','spaces')}
def fetch_tree(model):
    repo=model['id'];sha=model['sha'];old=old_trees.get(repo,{})
    if old.get('sha')==sha:return old
    files=[f for f in pages(f'https://huggingface.co/api/models/{repo}/tree/{sha}?recursive=true&limit=1000') if f['type']=='file']
    return dict(repo=repo,sha=sha,tags=model.get('tags',[]),files=files)
with ThreadPoolExecutor(8) as pool:
    gh_future=[pool.submit(github,g) for g in gh]
    trees=list(pool.map(fetch_tree,hf['models']))
    jobs={}
    code_ext={'.py','.cpp','.hpp','.h','.cc','.c','.cu','.rs','.sh','.md','.toml','.yaml','.yml','.json'}
    for repo in trees:
        for f in repo['files']:
            if f['oid'] in scan:continue
            if 'lfs' in f and Path(f['path']).suffix.lower() not in code_ext:continue
            if f['size']>8_000_000:continue
            jobs[f['oid']]=(repo,f)
    patterns={'backward_calls':r'\.backward\s*\(','optimizer_step_calls':r'\b(?:optimizer|optim)\.step\s*\(','ttnn_imports':r'(?m)^\s*(?:import ttnn|from ttnn import)','rollout_mentions':r'\brollout\b'}
    def inspect(job):
        repo,f=job;blob=get('https://huggingface.co/'+repo['repo']+'/resolve/'+repo['sha']+'/'+quote(f['path'])).content
        if len(blob)!=f['size']:raise ValueError('size mismatch '+f['path'])
        if not blob or b'\x00' in blob:return {}
        try:src=blob.decode('utf-8')
        except UnicodeDecodeError:return {}
        return dict(bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest(),**{k:len(re.findall(v,src)) for k,v in patterns.items()})
    scan.update({k:v for k,v in zip(jobs,pool.map(inspect,jobs.values())) if v});gh_rows,all_gh_paths=zip(*(f.result() for f in gh_future))
hf_rows=[]
for repo in trees:
    files=repo['files'];blobs=[scan[f['oid']] for f in files if f['oid'] in scan and not scan[f['oid']].get('error')]
    code=sum(Path(f['path']).suffix.lower() in {'.py','.cpp','.hpp','.h','.cc','.c','.cu','.rs','.sh'} for f in files)
    code_unscanned=[f['path'] for f in files if Path(f['path']).suffix.lower() in {'.py','.cpp','.hpp','.h','.cc','.c','.cu','.rs','.sh'} and f['oid'] not in scan]
    hf_rows.append(dict(repo=repo['repo'],revision=repo['sha'],files=len(files),code=code,source_doc_config=len(blobs),unscanned_code=code_unscanned,backward=sum(x['backward_calls'] for x in blobs),optimizer_step=sum(x['optimizer_step_calls'] for x in blobs),changed=repo['sha']!=old_trees.get(repo['repo'],{}).get('sha')))
gzwrite('github-files.json.gz',dict(zip((r['name'] for r in gh_rows),all_gh_paths)))
gzwrite('hf-files.json.gz',trees);gzwrite('hf-content-scan.json.gz',scan)
for name,rows in [('github',gh_rows),('huggingface',hf_rows)]:
    with (out/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
report=dict(observed_utc='2026-11-29',github=list(gh_rows),huggingface=hf_rows,datasets=len(hf['datasets']),spaces=len(hf['spaces']),changed_github=sum(r['method']!='unchanged since 11-24' for r in gh_rows),changed_hf=[r['repo'] for r in hf_rows if r['changed']])
(out/'snapshot.json').write_text(json.dumps(report,ensure_ascii=False))
print('refreshed',len(gh_rows),len(hf_rows),report['changed_github'],report['changed_hf'],sum(len(r['unscanned_code']) for r in hf_rows),flush=True)
