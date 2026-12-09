from pathlib import Path
from functools import partial
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from threading import Thread
from urllib.parse import urlsplit
from zipfile import ZipFile
from hashlib import sha256
import json,csv,sys
from playwright.sync_api import sync_playwright
D=Path(__file__).resolve().parent
root=Path('/workspace/workspace/outputs/vla-web/dist')
public='https://blackhole-vla-research-atlas.dla6415.chatgpt.site'
live='live' in sys.argv;server=None
class Quiet(SimpleHTTPRequestHandler):
 def log_message(self,*args):pass
if live:base=public;site=base+'/research-verdict'
else:
 server=ThreadingHTTPServer(('127.0.0.1',0),partial(Quiet,directory=str(root)));Thread(target=server.serve_forever,daemon=True).start()
 base='http://127.0.0.1:'+str(server.server_port);site=base+'/research-verdict.html'
rows=list(csv.DictReader((root/'brief/evidence/latency-x8.csv').open(encoding='utf-8-sig')))
assert len(rows)==22 and {int(r['x8_node']) for r in rows}=={5,13,21,29}
r=json.loads((root/'brief/evidence/x8-act-rollout.json').read_text())['rows']
assert len(r)==4 and all(a['initial_observation_matches_prior'] and a['actions_match_prior'] and a['old_vs_new_video_bytes_match'] for a in r)
with ZipFile(root/'blackhole-research-brief.zip') as z:
 assert z.testzip() is None and '다섯 가지 이유' in z.read('research-verdict.html').decode()
 for arm in r:
  asset='brief/media/act-full-'+arm['train']+'-'+arm['eval']+'.mp4'
  assert z.read(asset)==(root/asset).read_bytes()
with ZipFile(root/'kernel-downloads/latency-x8-replay.zip') as z:
 assert z.testzip() is None and z.read('tables/latency-x8.csv')==(root/'brief/evidence/latency-x8.csv').read_bytes()
with sync_playwright() as pw:
 b=pw.chromium.launch(args=['--no-sandbox']);ctx=b.new_context()
 assert not ctx.cookies()
 pg=ctx.new_page()
 for width in (1440,390):
  pg.set_viewport_size({'width':width,'height':900});pg.goto('about:blank')
  response=pg.goto(site+'#reasons');assert response.status==200
  assert pg.locator('#reasons ol > li').count()==5
  assert all(li.locator('h3').count()==1 and li.locator('.refs a').count()>=2 for li in pg.locator('#reasons li').all())
  assert pg.locator('#latency .latency-table tbody tr').count()==22
  for details in pg.locator('#latency details summary').all():details.click()
  assert pg.evaluate('document.documentElement.scrollWidth<=innerWidth+1'),width
  for table in pg.locator('.latency-table').all():assert table.evaluate('el=>el.offsetWidth<=el.parentElement.clientWidth+1')
  assert '20.4636' in pg.locator('#latency .latency-table tbody tr').first.inner_text()
  if not live:
   pg.locator('#reasons h2').scroll_into_view_if_needed();pg.screenshot(path=str(D/('reasons-'+str(width)+'.png')))
  pg.locator('#reasons a[href="#adapter"]').click()
  pg.wait_for_timeout(160)
  assert pg.locator('#adapter').is_visible()
  assert pg.locator('#adapter').evaluate('el=>el.getBoundingClientRect().top<innerHeight && el.getBoundingClientRect().bottom>0'), 'video anchor scroll'
  pg.goto(site+'#latency')
 for v in pg.locator('#act-x8-rollout video').all():
  v.evaluate('v=>{v.muted=true;return v.play()}')
  pg.wait_for_function('(url)=>Array.from(document.querySelectorAll("video")).some(v=>v.currentSrc.endsWith(url)&&v.currentTime>0&&v.videoWidth>0)',arg=v.get_attribute('src'))
  v.evaluate('v=>v.pause()')
 film_links=pg.locator('#act-x8-rollout td a').evaluate_all('(as)=>as.map(a=>a.href)')
 assert len(set(film_links))==4
 for film in film_links:
  pg.evaluate('''async url=>{
   const video=document.createElement('video');video.muted=true;video.src=url;
   document.body.append(video);await video.play();
   if(!video.currentTime)await new Promise(resolve=>video.addEventListener('timeupdate',resolve,{once:true}));
   if(!video.videoWidth||video.currentTime<=0)throw new Error(url);
   video.pause();video.remove();
  }''',film)
 for name in ['mapush','decplm','adapter']:
  pg.goto(site+'#'+name)
  panel=pg.locator('#'+name)
  panel.locator('[data-pair-play]').click()
  pg.wait_for_function('(id)=>Array.from(document.querySelectorAll("#"+id+" video")).every(v=>v.readyState>=2&&v.currentTime>0&&v.videoWidth>0)',arg=name)
  panel.locator('[data-pair-play]').click()
 assets=set(pg.locator('#reasons a, #latency a, #act-x8-rollout video').evaluate_all('(arr)=>arr.map(e=>e.getAttribute("href")||e.getAttribute("src"))'))
 for url in sorted(assets):
  if url.startswith('#'):
   assert pg.locator(url).count()==1,url
   continue
  if url.startswith(public+'/'):url=url[len(public)+1:]
  if url.startswith('https://'):continue
  resp=ctx.request.get(base+'/'+url)
  assert resp.status==200 and sha256(resp.body()).digest()==sha256((root/url).read_bytes()).digest(),url
 assert 'research-verdict.html#reasons' in ctx.request.get(base+'/').text()
 b.close()
if server:server.shutdown();server.server_close()
print('Verified', 'public' if live else 'local','numbered evidence, mobile and desktop bounds, video deep links, 22 rows and 4 ACT films, ZIP and linked resources:',len(assets))
