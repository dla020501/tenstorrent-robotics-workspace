from pathlib import Path
from urllib.parse import urlsplit
import json,termios,urllib.request,hashlib
from playwright.sync_api import sync_playwright
attrs=termios.tcgetattr(0);attrs[3]&=~termios.ECHO;termios.tcsetattr(0,termios.TCSANOW,attrs)
print('Ready for live site check',flush=True)
secret=input().strip()
host='blackhole-vla-research-atlas.dla6415.chatgpt.site'
base='https://'+host
root=Path('/workspace/workspace/outputs/vla-web/dist')
for name in ['blackhole-research-brief.zip','brief/evidence/flash-test.json','brief/media/mapush-cpu.mp4','brief/media/decplm-npu.mp4','brief/media/adapter-cpu-tree.mp4']:
    req=urllib.request.Request(base+'/'+name,headers={'OAI-Sites-Authorization':'Bearer '+secret,'Accept-Encoding':'identity'})
    with urllib.request.urlopen(req,timeout=35) as r:
        assert r.status==200 and r.read()==(root/name).read_bytes(),name
with sync_playwright() as p:
    browser=p.chromium.launch(args=['--no-sandbox'])
    ctx=browser.new_context(viewport={'width':1440,'height':980})
    def auth(route):
        if urlsplit(route.request.url).hostname==host:route.continue_(headers={**route.request.headers,'OAI-Sites-Authorization':'Bearer '+secret})
        else:route.continue_()
    ctx.route('**/*',auth)
    page=ctx.new_page();page.set_default_timeout(22000)
    assert page.goto(base+'/',wait_until='domcontentloaded').status==200
    page.locator('a[href="research-verdict.html"]').first.click()
    assert page.get_by_role('heading',level=1).count()==1 and '주 장비로' in page.locator('h1').inner_text()
    for id in ['mapush','decplm','adapter']:
        page.locator('#tab-'+id).click();panel=page.locator('#'+id)
        panel.locator('[data-pair-play]').click()
        page.wait_for_function('(id)=>[...document.querySelectorAll("#"+id+" video")].every(v=>v.currentTime>0&&v.videoWidth>0)',arg=id)
        panel.locator('[data-pair-play]').click()
    page.locator('a[href="brief/read/flash-test.json.html"]').click()
    assert 'BFLOAT16' in page.locator('pre code').inner_text()
    browser.close()
print('Verified deployed homepage navigation, three pairs playing, flash test viewer, and five exact downloadable contents including archive.')
