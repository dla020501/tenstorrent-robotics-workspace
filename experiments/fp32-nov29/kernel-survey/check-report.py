from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from functools import partial
from threading import Thread
from urllib.parse import urlsplit
from hashlib import sha256
from zipfile import ZipFile
from io import BytesIO
import sys
from playwright.sync_api import sync_playwright
work=Path('/data/s2/minseok/fp32-nov29/kernel-survey')
root=Path('/workspace/workspace/outputs/vla-web/dist')
class Quiet(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass
live='live' in sys.argv
server=None
if live:
    base='https://blackhole-vla-research-atlas.dla6415.chatgpt.site'
    path='/research-verdict'
else:
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(Quiet,directory=str(root)))
    Thread(target=server.serve_forever,daemon=True).start()
    base='http://127.0.0.1:'+str(server.server_port)
    path='/research-verdict.html'
with sync_playwright() as pw:
    b=pw.chromium.launch(args=['--no-sandbox'])
    ctx=b.new_context()
    p=ctx.new_page()
    for width in [1440,390]:
        p.set_viewport_size({'width':width,'height':900})
        p.goto('about:blank')
        res=p.goto(base+path+'#operator-support')
        assert res.status==200
        assert '논문 재현' in p.locator('#operator-support h2').inner_text()
        assert p.locator('#operator-support table tbody tr').count()==8
        assert p.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
        assert p.locator('.survey-table').evaluate('(el)=>el.offsetWidth<=el.parentElement.offsetWidth+1')
        p.locator('#operator-support h2').scroll_into_view_if_needed()
        if not live:p.screenshot(path=str(work/('table-'+str(width)+'.png')))
    if not p.locator('.support-method').evaluate('(el)=>el.open'):p.locator('.support-method summary').click()
    links=p.locator('#operator-support a').evaluate_all('(es)=>es.map(e=>e.getAttribute("href"))')
    for url in sorted(set(links)):
        if url.startswith('#'):
            assert p.locator(url).count()==1
        elif not url.startswith('http'):
            response=ctx.request.get(base+'/'+url)
            data=response.body()
            assert response.status==200 and sha256(data).digest()==sha256((root/url).read_bytes()).digest(),url
            if url.endswith('.zip'):
                with ZipFile(BytesIO(data)) as z:
                    assert z.testzip() is None and any(n.endswith('.py') for n in z.namelist()),url
    ctx.close();b.close()
if server:server.shutdown();server.server_close()
print('Published' if live else 'Local', 'desktop/mobile, 8 evidence rows,',len(set(links)),'unique evidence/anchor/source destinations, all local first-party checksums and 4 archive CRCs passed.')
