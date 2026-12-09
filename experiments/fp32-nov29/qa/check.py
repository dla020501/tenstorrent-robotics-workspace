from pathlib import Path
from urllib.parse import unquote,urlsplit
from html.parser import HTMLParser
from collections import Counter
import json,sys
from playwright.sync_api import sync_playwright
root=Path('/workspace/workspace/outputs');ann=root/'blackhole-fp32-evidence/dist';atlas=root/'vla-web/dist'
class Page(HTMLParser):
    def __init__(self):super().__init__();self.urls=[];self.ids=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:self.ids.append(a['id'])
        if tag in ('a','link','script','video'):
            link=a.get('href',a.get('src',''))
            if link:self.urls.append(link)
pages=[ann/'index.html',ann/'reproduce.html',ann/'repositories.html',atlas/'fp32.html',*(ann/'view').rglob('*.html')]
for file in pages:
    p=Page();p.feed(file.read_text())
    for u in p.urls:
        if u.startswith(('https://','http://')):continue
        if u.startswith('#'):assert unquote(u[1:]) in p.ids,(file,u);continue
        parts=urlsplit(u);dst=(file.parent/unquote(parts.path)).resolve()
        assert dst.exists(),(file,u)
models=json.loads((ann/'measurements.json').read_text());assert len(models)==21 and len({r['slug'] for r in models})==21
m=next(r for r in models if r['slug']=='mapush');assert [v['success'] for v in m['arms']]==[169,159,163,168]
for r in models:
    assert r['videos'], r['name']
    assert r['sources'],r['name']
    for item in r['raw']+r['sources']+r['videos']:
        assert (ann/unquote(item['url'])).exists()
    for arm in r['arms']:assert 0<=arm['success']<=arm['total']
import os
if os.getenv('VERIFY_FINAL_FP32'):
    by_slug={r['slug']:r for r in models}
    assert all(all(a['total']>0 for a in r['arms']) for r in models if r['slug']!='humanvla')
    assert [a['total'] for a in by_slug['humanvla']['arms']]==[0]*4
    for key in ('openvla','rl4vla','vla-rft','rlinf-vla'):
        assert [(a['success'],a['steps']) for a in by_slug[key]['arms']]==[(1,[82])]*4
    assert [v['steps'] for v in by_slug['octo']['arms']]==[[137],[138],[138],[137]]
    assert [v['steps'] for v in by_slug['groot']['arms']]==[[160],[131],[133],[134]]
    assert [v['success'] for v in by_slug['vla-adapter']['arms']]==[0,1,0,1]
    assert [v['steps'] for v in by_slug['diffusion-policy']['arms']]==[[199]]*4
    assert any('추가 CPU 단독' in x.get('text','') for x in by_slug['vla-adapter']['extra'])
    assert len([v for v in by_slug['decplm']['videos'] if 'evaluation.mp4' in v['name']])==15
    for key in ('groot','octo'):
        assert len([v for v in by_slug[key]['videos'] if 'fp32loss' in v['name']])==4
    full=next(x for x in by_slug['smolvla']['extra'] if '전체 action expert' in x.get('label',''))
    assert [v['steps'] for v in full['arms']]==[[250]]*4
from functools import partial
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
import socket,threading
class Silent(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass
for directory,port in [(atlas,8763),(ann,8764)]:
    with socket.socket() as sock:
        in_use=sock.connect_ex(('127.0.0.1',port))==0
    if not in_use:
        server=ThreadingHTTPServer(('127.0.0.1',port),partial(Silent,directory=str(directory)))
        threading.Thread(target=server.serve_forever,daemon=True).start()
with sync_playwright() as p:
    b=p.chromium.launch(args=['--no-sandbox']);desktop=b.new_page(viewport={'width':1440,'height':980})
    assert desktop.goto('http://127.0.0.1:8763/fp32.html').status==200
    assert desktop.locator('tbody tr').count()==21
    desktop.screenshot(path=str(Path(__file__).parent/'atlas.png'))
    desktop.goto('http://127.0.0.1:8764/#act')
    section=desktop.locator('section#act')
    section.locator('details.video-collection summary').click();section.locator('.movie').first.click()
    desktop.wait_for_function("document.querySelector('#act video').readyState>=1")
    assert section.locator('video').evaluate('(v)=>v.videoWidth>0')
    section.locator('details').nth(1).locator('summary').click()
    section.locator('details').nth(1).locator('li a').first.click();assert desktop.locator('pre code').count()==1
    mobile=b.new_page(viewport={'width':390,'height':844});mobile.goto('http://127.0.0.1:8764/')
    assert mobile.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
    mobile.goto('http://127.0.0.1:8763/fp32.html')
    assert mobile.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
    mobile.screenshot(path=str(Path(__file__).parent/'mobile.png'))
    b.close()
print('21 models; checked HTML',len(pages),'video files',sum(len(r['videos']) for r in models))
