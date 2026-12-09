import sys,json,hashlib,zipfile,csv,io
from pathlib import Path
from urllib.parse import urlsplit,unquote
from contextlib import contextmanager
from functools import partial
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from threading import Thread
from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup
D=Path(__file__).resolve().parent; S=Path('/workspace/workspace/outputs/blackhole-vla-training-public/dist');A=Path('/workspace/workspace/outputs/vla-web/dist')
B='https://blackhole-vla-training.dla6415.chatgpt.site';P='https://blackhole-vla-research-atlas.dla6415.chatgpt.site'
live='live' in sys.argv
@contextmanager
def serve(path,public):
 if live:yield public;return
 class H(SimpleHTTPRequestHandler):
  def log_message(self,*_):pass
 server=ThreadingHTTPServer(('127.0.0.1',0),partial(H,directory=str(path)))
 Thread(target=server.serve_forever,daemon=True).start()
 try:yield 'http://127.0.0.1:'+str(server.server_port)
 finally:server.shutdown();server.server_close()
raw=json.loads((S/'data/native/matrix.json').read_text())
ids=[r['id'] for r in raw];assert len(set(ids))==21
for f in (S/'data/native').glob('*.json'):
 json.loads(f.read_text(),parse_constant=lambda s:(_ for _ in ()).throw(ValueError((str(f),s))))
for f in (S/'code/native').glob('*.zip'):
 with zipfile.ZipFile(f) as zi:assert zi.testzip() is None,f
with (S/'data/native/model-comparison.csv').open(encoding='utf-8-sig') as f:assert [r['모델'] for r in csv.DictReader(f)]==[a['name'] for a in raw]
doc=BeautifulSoup((S/'native-port.html').read_text(),'html.parser')
refs=set()
for el in doc.select('a[href],video[src],link[href]'):
 s=urlsplit(el.get('href') or el['src'])
 if s.netloc:continue
 if not s.path:assert doc.find(id=s.fragment),s.fragment;continue
 p=S/unquote(s.path);assert p.is_file(),p;refs.add(p.relative_to(S).as_posix())
 if s.fragment:assert BeautifulSoup(p.read_text(),'html.parser').find(id=s.fragment),s
assert [r['id'] for r in doc.select('#matrix tbody tr')]==ids
assert all(len(r.select('td'))==4 and len(r.select('a'))>=3 for r in doc.select('#matrix tbody tr'))
for r in raw:refs.add(r['evidence'])
assert len(doc.select('video'))>=7
assert '원본 CPU·원본 NPU' in (A/'research-verdict.html').read_text()
assert 'native-port.html' in (S/'index.html').read_text()
with serve(S,B) as base,serve(A,P) as atlas,sync_playwright() as pw:
 browser=pw.chromium.launch(args=['--no-sandbox']);ctx=browser.new_context();assert not ctx.cookies();page=ctx.new_page()
 for w in (390,1365):
  page.set_viewport_size({'width':w,'height':900});resp=page.goto(base+'/native-port.html');assert resp.status==200
  assert page.locator('#matrix tbody tr').count()==21 and page.locator('#full tbody tr').count()>=9
  assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
  assert page.locator('#full-pi0').is_visible() and page.locator('#decplm').is_visible()
  if w==390 and not live:page.screenshot(path=str(D/'native-mobile.png'))
 for v in page.locator('video').all():
  v.evaluate("""async v=>{v.muted=true;await v.play();if(!v.currentTime)await new Promise(ok=>v.addEventListener('timeupdate',ok,{once:true}));if(!v.videoWidth)throw Error('no video');v.pause()}""")
 resp=page.goto(atlas+('/research-verdict' if live else '/research-verdict.html'));assert resp.status==200,resp.status
 assert page.locator('a[href="'+B+'/native-port.html"]').count()>=1
 if live:
  for ref in sorted(refs):
   resp=ctx.request.get(base+'/'+ref,timeout=90000);assert resp.status==200,(ref,resp.status)
   assert hashlib.sha256(resp.body()).digest()==hashlib.sha256((S/ref).read_bytes()).digest(),ref
 browser.close()
print('Public anonymous' if live else 'Local', '21 matched rows,',len(doc.select('#full tbody tr')),'additional full-network / full expert comparisons,',len(doc.select('video')),'playable movies,',len(refs),'linked artifacts. Checks passed.')
