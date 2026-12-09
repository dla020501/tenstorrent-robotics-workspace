import json
import sys
from pathlib import Path
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright

base='https://blackhole-vla-research-atlas.dla6415.chatgpt.site'
token=sys.stdin.readline().strip()
assert token
report={}
with sync_playwright() as p:
    browser=p.chromium.launch(args=['--no-sandbox','--autoplay-policy=no-user-gesture-required'])
    context=browser.new_context(ignore_https_errors=True,service_workers='block')
    def same_origin(route):
        req=route.request
        parsed=urlsplit(req.url)
        if parsed.scheme!='https' or parsed.netloc!=urlsplit(base).netloc or req.resource_type=='image':
            route.abort()
            return
        h=dict(req.headers)
        h['OAI-Sites-Authorization']='Bearer '+token
        response=route.fetch(headers=h,max_redirects=0,timeout=50000)
        route.fulfill(response=response)
    context.route('**/*', same_origin)
    page=context.new_page()
    page.goto(base+'/', wait_until='domcontentloaded')
    report['table_rows']=page.locator('tr[data-row]').count()
    assert report['table_rows']==21
    page.goto(base+'/models/mapush',wait_until='domcontentloaded')
    report['mapush_heading']=page.locator('h1').inner_text()
    report['matrix']=page.locator('#matrix tbody tr').all_inner_texts()
    report['videos']=page.locator('#videos video').count()
    first=page.locator('#code .filelist a').first
    code=first.get_attribute('href')
    page.goto(base+'/'+code.removeprefix('../').removesuffix('.html'),wait_until='domcontentloaded')
    report['source_title']=page.locator('h1').inner_text()
    page.locator('#L1').wait_for(state='visible')
    query=sys.argv[2] if len(sys.argv)>2 else 'model=mapush'
    page.goto(base+'/compare?'+query,wait_until='domcontentloaded')
    page.locator('#pair-play').click()
    page.wait_for_function("Array.from(document.querySelectorAll('.comparepane video')).every(v=>v.currentTime>.2 && v.videoWidth>0)",timeout=50000)
    report['pair']=page.locator('#pair-choice option:checked').inner_text()
    report['frames']=page.locator('.comparepane video').evaluate_all('nodes=>nodes.map(v=>[v.videoWidth,v.videoHeight,v.currentTime])')
    browser.close()
Path(sys.argv[1]).write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False))
