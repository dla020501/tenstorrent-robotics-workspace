"""Verify the kernel report and its evidence from a browser without site credentials."""
from pathlib import Path
from functools import partial
from hashlib import sha256
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from threading import Thread
from urllib.parse import urlsplit
import csv,sys
from playwright.sync_api import sync_playwright
root=Path('/workspace/workspace/outputs/vla-web/dist')
live=len(sys.argv)>1
if live:
    origin='https://blackhole-vla-research-atlas.dla6415.chatgpt.site'
else:
    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(Quiet,directory=str(root)))
    Thread(target=server.serve_forever,daemon=True).start()
    origin=f'http://127.0.0.1:{server.server_port}'
with sync_playwright() as pw:
    browser=pw.chromium.launch(args=['--no-sandbox'])
    ctx=browser.new_context(viewport={'width':390,'height':844})
    assert not ctx.cookies()
    pg=ctx.new_page()
    page_path='/research-verdict' if live else '/research-verdict.html'
    assert pg.goto(origin+page_path+'#kernels').status==200
    assert pg.locator('#kernels h2').inner_text().startswith('ACT의 손실')
    pg.locator('.model-kernels summary').click()
    assert pg.locator('.model-kernels tbody tr').count()==21
    assert pg.evaluate('document.documentElement.scrollWidth <= innerWidth+1')
    pg.locator('#kernels article details summary').click()
    for video in pg.locator('#kernels article details video').all():
        video.evaluate('(v)=>{v.muted=true; return v.play()}')
        video.evaluate('(v)=>new Promise(resolve=>{if(v.currentTime>0)resolve();else v.addEventListener("timeupdate",resolve,{once:true})})')
        assert video.evaluate('v=>v.videoWidth>0 && v.currentTime>0')
        video.evaluate('v=>v.pause()')
    rows=list(csv.DictReader((root/'brief/evidence/kernel-models.csv').open(encoding='utf-8-sig')))
    files={urlsplit(u).path for row in rows for u in row['원시 실행 기록'].split(' | ')}
    files.update('/'+p.relative_to(root).as_posix() for p in (root/'kernel-downloads').glob('*.zip'))
    files.update(['/blackhole-research-brief.zip','/brief/read/layernorm-ttnn.mlir.html','/brief/read/norm-buffers.json.html','/brief/read/act-training-pilots.json.html','/brief/read/world-summary.json.html'])
    for f in sorted(files):
        res=ctx.request.get(origin+f)
        assert res.status==200,(f,res.status)
        assert sha256(res.body()).digest()==sha256((root/f.lstrip('/')).read_bytes()).digest(),f
    browser.close()
if not live:server.shutdown();server.server_close()
print('Public' if live else 'Local','21 model rows, 2 ACT videos, mobile viewport,',len(files),'hashed evidence and downloads passed.')
