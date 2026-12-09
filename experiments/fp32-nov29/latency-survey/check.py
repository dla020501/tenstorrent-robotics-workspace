from functools import partial
from hashlib import sha256
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit
from zipfile import ZipFile
import csv,json,sys
from playwright.sync_api import sync_playwright
D=Path(__file__).resolve().parent
root=Path('/workspace/workspace/outputs/vla-web/dist')
official='https://blackhole-vla-research-atlas.dla6415.chatgpt.site'
csvpath=root/'brief/evidence/latency.csv'
data=list(csv.DictReader(csvpath.open(encoding='utf-8-sig')))
assert len(data)==22
for r in data:
    for field in ('cpu','resident','roundtrip'):
        x,y=(r[field+s] for s in ('_p50_ms','_p95_ms'))
        if x:assert 0<float(x)<=float(y)
    assert int(r['n'])>=60
with ZipFile(root/'blackhole-research-brief.zip') as share:
    assert share.testzip() is None
    for f in (root/'brief/code').glob('latency-*.zip'):
        assert share.read('brief/code/'+f.name)==f.read_bytes()
class Quiet(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass
server=None;live='live' in sys.argv
if live:base=official;page='/research-verdict'
else:
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(Quiet,directory=str(root)))
    Thread(target=server.serve_forever,daemon=True).start()
    base='http://127.0.0.1:'+str(server.server_port);page='/research-verdict.html'
with sync_playwright() as pw:
    browser=pw.chromium.launch(args=['--no-sandbox']);ctx=browser.new_context()
    pg=ctx.new_page();assert not ctx.cookies()
    for width in (1440,390):
        pg.set_viewport_size({'width':width,'height':900});pg.goto('about:blank')
        assert pg.goto(base+page+'#latency').status==200
        assert pg.locator('#latency .latency-table').count()==2
        assert pg.locator('#latency table tbody tr').count()==len(data)
        assert pg.get_by_role('heading',name='CPU 스레드 수를 늘려도 같은 결론인가').is_visible()
        for el in pg.locator('#latency details summary').all():el.click()
        assert pg.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
        for t in pg.locator('#latency table').all():
            assert t.evaluate('(el)=>el.offsetWidth<=el.parentElement.clientWidth+1')
        first=pg.locator('#latency table tbody tr').first
        assert '20.6406' in first.inner_text(),first.inner_text()
        if not live:
            first.scroll_into_view_if_needed();pg.screenshot(path=str(D/('latency-'+str(width)+'.png')))
    urls=set(pg.locator('#latency a').evaluate_all('(es)=>es.map(e=>e.getAttribute("href"))'))
    for u in sorted(urls):
        if u.startswith('#'):
            assert pg.locator(u).count()==1
            continue
        if u.startswith(official+'/'):u=u[len(official)+1:]
        if u.startswith('https://'):continue
        r=ctx.request.get(base+'/'+u)
        assert r.status==200 and sha256(r.body()).digest()==sha256((root/u).read_bytes()).digest(),u
        if u.endswith('.zip'):
            z=ZipFile(BytesIO(r.body()));assert z.testzip() is None
    index=ctx.request.get(base+'/');assert '#latency' in index.text()
    browser.close()
if server:server.shutdown();server.server_close()
print('public' if live else 'local','22 measured rows; desktop, mobile, expandable details, share ZIP, linked materials and archive checksums passed.')
