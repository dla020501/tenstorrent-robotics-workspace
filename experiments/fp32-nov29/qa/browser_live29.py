"""Open the owner-private deployed artifacts, exercise navigation, code, video, and table."""
import json,termios
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright
attrs=termios.tcgetattr(0);attrs[3]&=~termios.ECHO;termios.tcsetattr(0,termios.TCSANOW,attrs)
print('Ready for live browser',flush=True);t=json.loads(input())
atlas='blackhole-vla-research-atlas.dla6415.chatgpt.site';annex='blackhole-fp32-evidence.dla6415.chatgpt.site'
tokens={atlas:t['atlas'],annex:t['annex']}
with sync_playwright() as p:
    browser=p.chromium.launch(args=['--no-sandbox'])
    context=browser.new_context(viewport={'width':1440,'height':1000})
    def auth(route):
        req=route.request;host=urlsplit(req.url).hostname
        if host in tokens:route.continue_(headers={**req.headers,'OAI-Sites-Authorization':'Bearer '+tokens[host]})
        else:route.continue_()
    context.route('**/*',auth)
    page=context.new_page();page.set_default_timeout(25000)
    assert page.goto('https://'+atlas+'/fp32',wait_until='domcontentloaded').status==200
    assert page.locator('tbody tr').count()==21
    assert '1,288' in page.locator('main').inner_text()
    page.locator('tr#vla-adapter a.name').click()
    sec=page.locator('section#vla-adapter');sec.locator('details.video-collection summary').click()
    movie=sec.locator('.movie').filter(has_text='adapter_tree_control-cpu-tree').first;movie.click()
    page.wait_for_function("document.querySelector('#vla-adapter video').readyState>=1")
    dims=sec.locator('video').evaluate('v=>[v.videoWidth,v.videoHeight,v.duration]')
    details=sec.locator('details').filter(has=page.locator('summary',has_text='실행한 코드')).first
    details.locator('summary').click();details.locator('li a').filter(has_text='adapter_tree_control.py').first.click()
    assert page.locator('pre code').count()==1
    assert page.goto('https://'+annex+'/repositories',wait_until='domcontentloaded').status==200
    assert page.locator('#github tbody tr').count()==163 and page.locator('#hf tbody tr').count()==53
    print('Live browser verified 21 model rows, code viewer, VLA-Adapter video',dims,'and 216 repository rows.',flush=True)
    browser.close()
