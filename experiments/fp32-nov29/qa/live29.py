import hashlib,json,re,sys,termios,urllib.request,urllib.error
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit
attrs=termios.tcgetattr(0);attrs[3]&=~termios.ECHO;termios.tcsetattr(0,termios.TCSANOW,attrs)
print('Ready for private Site checks',flush=True)
hosts=json.loads(input());base=Path('/workspace/workspace/outputs');ann=base/'blackhole-fp32-evidence/dist';atlas=base/'vla-web/dist'
rows=json.loads((ann/'measurements.json').read_text());act=next(r for r in rows if r['slug']=='act')
adapter=next(r for r in rows if r['slug']=='vla-adapter');endpoints=[v['url'] for v in adapter['videos'] if 'tree' in v['name']]
groot=next(r for r in rows if r['slug']=='groot')
endpoints.extend(v['url'] for v in groot['videos'] if v['name'].endswith('groot-fp32loss-1.mp4'))
endpoints.extend(v['url'] for v in act['videos'] if v['name'].endswith('act-full-tt-tt.mp4'))
mapush=next(r for r in rows if r['slug']=='mapush')
endpoints.extend(v['url'] for v in mapush['videos'] if v['name'].endswith('seed2026_xla_resident_xla_vector_1.mp4'))
paths={'annex':['index.html','measurements.csv','measurements.json','repositories.html','inventory/huggingface.csv',act['sources'][0]['viewer'],act['videos'][0]['url'],*endpoints],'atlas':['index.html','fp32.html','models/mapush.html']}
def check(task):
    group,f=task
    info=hosts[group];host='https://'+('blackhole-fp32-evidence' if group=='annex' else 'blackhole-vla-research-atlas')+'.dla6415.chatgpt.site'
    path=('/' if f=='index.html' else '/'+f.removesuffix('.html')) if f.endswith('.html') else '/'+f
    req=urllib.request.Request(host+path,headers={'OAI-Sites-Authorization':'Bearer '+info,'Accept-Encoding':'identity'})
    with urllib.request.urlopen(req,timeout=45) as res:raw=res.read();code=res.status;mime=res.headers.get_content_type()
    ref=((ann if group=='annex' else atlas)/f).read_bytes()
    if f.endswith('.html'):
        pattern=rb'<main(?:\s[^>]*)?>.*?</main>';a=re.search(pattern,raw,re.S);b=re.search(pattern,ref,re.S)
        equal=bool(a and b and a.group()==b.group())
    else:equal=raw==ref
    return dict(group=group,path=path,code=code,mime=mime,equal=equal,bytes=len(raw))
todo=[(g,f) for g in hosts for f in paths[g]]
with ThreadPoolExecutor(max_workers=6) as pool:out=list(pool.map(check,todo))
print(json.dumps(out))
assert all(q['equal'] for q in out)
