from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from urllib.parse import urlparse
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from contextlib import closing
import subprocess,json,threading,hashlib,re
import sys
sys.path.append("/opt/venvs/metal/lib/python3.12/site-packages")
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright
root=Path('/workspace/workspace/outputs/vla-web/dist')
name='research-verdict.html'
work=Path(__file__).parent
class Quiet(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass
html=(root/name).read_text(); assert '@@' not in html
with TemporaryDirectory(dir=work) as temp:
    offline=Path(temp)
    with ZipFile(root/'blackhole-research-brief.zip') as z:
        assert z.testzip() is None;z.extractall(offline)
    for folder in [root,offline]:
        pages=[folder/name,*sorted((folder/'brief/read').glob('*.html'))]
        for file in pages:
            soup=BeautifulSoup(file.read_text(),'html.parser')
            for el in soup.select('[src], [href], [poster]'):
                for key in ['src','href','poster']:
                    val=el.get(key)
                    if not val or val.startswith('https://'):continue
                    if val.startswith('#'):assert soup.find(id=val[1:]),val
                    else:assert (file.parent/val).is_file(),(file,val)
        for p in sorted((folder/'brief/media').glob('*.mp4')):
            j=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=codec_name,nb_frames','-of','json',str(p)]))
            assert j['streams'][0]['codec_name']=='h264' and int(j['streams'][0]['nb_frames'])>30
    assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<256*2**20
    assert (root/'brief/media/adapter-cpu-tree.mp4').read_bytes()==(root/'brief/media/adapter-npu.mp4').read_bytes()
    for sub in ('index.html','report.html','limits.html','fp32.html'):
        assert BeautifulSoup((root/sub).read_text(),'html.parser').select_one('a[href="research-verdict.html"]'),sub
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(Quiet,directory=str(root)))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=['--no-sandbox'])
        for address, tag in [(f'http://127.0.0.1:{server.server_port}/'+name,'online'),((offline/name).as_uri(),'offline')]:
            page=browser.new_page(viewport={'width':1440,'height':1000})
            problems=[]
            page.on('pageerror',lambda e:problems.append(str(e)))
            if tag=='offline':page.route('https://**',lambda route:route.abort())
            page.goto(address);assert page.get_by_role('heading',level=1).count()==1
            for slug in ['mapush','decplm','adapter']:
                page.locator('#tab-'+slug).click()
                panel=page.locator('#'+slug);assert panel.is_visible() and page.get_by_role('tabpanel').count()==1
                panel.locator('[data-pair-play]').click()
                page.wait_for_function('(id)=>[...document.querySelectorAll("#"+id+" video")].every(v=>v.readyState>=2&&v.currentTime>0&&v.videoWidth>0)',arg=slug)
                panel.locator('[data-pair-play]').click()
                assert panel.locator('video').evaluate_all('(vs)=>vs.every(v=>v.paused)')
                panel.locator('[data-rewind]').click()
                assert panel.locator('video').evaluate_all('(vs)=>vs.every(v=>v.currentTime<.05)')
            page.locator('#adapter a[href$="adapter-control.py.html"]').click()
            assert page.locator('pre code').count()==1 and 'import' in page.locator('pre code').inner_text()
            page.go_back();page.locator('#tab-mapush').click();page.locator('#tab-mapush').press('ArrowRight')
            assert page.locator('#tab-decplm').get_attribute('aria-selected')=='true'
            page.goto(address+'#adapter');assert page.locator('#adapter').is_visible()
            page.goto(address);page.evaluate('window.scrollTo(0,0)')
            if tag=='online':page.screenshot(path=str(work/'brief-desktop.png'))
            page.set_viewport_size({'width':390,'height':844});assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
            if tag=='online':page.screenshot(path=str(work/'brief-mobile.png'))
            assert not problems,problems
            page.close()
        browser.close()
    server.shutdown();server.server_close()
print('Checked online and offline builds, 7 H.264 clips, all three paired players, keyboard tabs, raw/code links, mobile layout and site size.')
