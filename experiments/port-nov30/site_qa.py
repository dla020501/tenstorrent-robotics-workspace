from contextlib import contextmanager
from functools import partial
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from threading import Thread
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import csv,json,sys
from playwright.sync_api import sync_playwright
from urllib.parse import urlsplit,unquote
from bs4 import BeautifulSoup
S=Path('/workspace/workspace/outputs/blackhole-vla-training-public/dist')
A=Path('/workspace/workspace/outputs/vla-web/dist')
B='https://blackhole-vla-training.dla6415.chatgpt.site';P='https://blackhole-vla-research-atlas.dla6415.chatgpt.site'
live='live'in sys.argv
@contextmanager
def serving(directory,url):
    if live:yield url;return
    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self,*args):pass
    serv=ThreadingHTTPServer(('127.0.0.1',0),partial(Quiet,directory=str(directory)))
    Thread(target=serv.serve_forever,daemon=True).start()
    try:yield 'http://127.0.0.1:'+str(serv.server_port)
    finally:serv.shutdown();serv.server_close()
expected=json.loads((S/'data/learning-summary.json').read_text())
assert len(expected['models'])==16 and len(set(r['id'] for r in expected['models']))==16
assert all((S/f['video']).is_file() and sha256((S/f['video']).read_bytes()).hexdigest()==f['sha256'] for f in json.loads((S/'data/video-index.json').read_text()))
assets=set()
for p in [S/'index.html',S/'videos.html',*(S/'read').glob('*.html')]:
    d=BeautifulSoup(p.read_text(),'html.parser')
    for e in d.select('a[href],video[src],img[src],link[href]'):
        key='href' if e.has_attr('href') else 'src'
        u=urlsplit(e[key])
        if u.netloc:continue
        if not u.path:
            assert d.find(id=u.fragment),u.fragment
        else:
            local=(p.parent/unquote(u.path)).resolve()
            assert local.is_file(),(p.name,u.path)
            if p.name=='index.html':assets.add(local.relative_to(S).as_posix())
for p in (S/'code').rglob('*.zip'):
    with ZipFile(p) as z:assert z.testzip() is None,p
with serving(S,B) as base,serving(A,P) as primary,sync_playwright() as pw:
    b=pw.chromium.launch(args=['--no-sandbox']);ctx=b.new_context();assert not ctx.cookies()
    pg=ctx.new_page()
    for width in [1365,390]:
        pg.set_viewport_size({'width':width,'height':960})
        r=pg.goto(base+'/#models');assert r.status==200
        assert len(pg.locator('#models tbody tr').all())==16
        assert pg.locator('#long article').count()==len(expected['extended'])
        assert pg.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
        assert pg.locator('#long img').evaluate_all('(els)=>els.every(el=>el.complete && el.naturalWidth>0)')
        assert pg.locator('#octo').is_visible()
        r=pg.goto(primary+('/research-verdict' if live else '/research-verdict.html')+'#port-status')
        assert r.status==200 and pg.locator('#port-status tbody tr').count()==21
        assert pg.locator('#port-status a[href^="'+B+'"]').count()==18
        assert pg.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
        if not live:pg.screenshot(path='/data/s2/minseok/port-nov30/ports-'+str(width)+'.png')
    pg.goto(base+'/#films')
    for v in pg.locator('#films video').all():
        v.evaluate('''async v=>{v.muted=true;await v.play();if(!v.currentTime)await new Promise(ok=>v.addEventListener('timeupdate',ok,{once:true}));if(!v.videoWidth)throw Error("video failed");v.pause()}''')
    if live:
        for f in sorted(assets):
            r=ctx.request.get(base+'/'+f)
            assert r.status==200 and sha256(r.body()).hexdigest()==sha256((S/f).read_bytes()).hexdigest(),(f,r.status)
    else:pg.screenshot(path='/data/s2/minseok/port-nov30/films-mobile.png')
    b.close()
print('Verified', 'anonymous public' if live else 'local', '21 placement rows, 16 studies,',len(expected['extended']),'curves,',len(expected['pairs']),'video pairs, ZIP CRCs,',len(assets),'linked evidence assets.')
