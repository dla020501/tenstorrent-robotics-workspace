import json
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
u='http://127.0.0.1:8763/'
out=Path(__file__).parent
with sync_playwright() as p:
 browser=p.chromium.launch(args=['--no-sandbox','--autoplay-policy=no-user-gesture-required'])
 page=browser.new_page(viewport={'width':1440,'height':1000},device_scale_factor=1)
 errors=[]
 page.on('pageerror',lambda e:errors.append(str(e)))
 page.goto(u);page.screenshot(path=str(out/'desktop.png'))
 assert page.locator('tr[data-row]:visible').count()==21
 page.get_by_role('button',name='다중 로봇 RL').click()
 assert page.locator('tr[data-row]:visible').count()==2
 for model in ['mapush','decplm']:
  page.goto(u+'models/'+model+'.html')
  assert page.locator('#matrix tbody tr').count()==4
  assert page.locator('#code .filelist a').count()>5
  assert page.locator('#videos video').count()>8
  source=page.locator('#code .filelist a').first
  source.click();page.locator('#L1').wait_for(state='visible')
  page.goto(u+'compare.html?model='+model)
  assert model in page.locator('#pair-choice option:checked').inner_text().lower()
  page.locator('#pair-play').click()
  page.wait_for_function("Array.from(document.querySelectorAll('.comparepane video')).every(v=>!v.paused && v.currentTime>0.15 && v.videoWidth>0)")
 page.goto(u)
 page.get_by_role('button',name='경로별 차이').click()
 assert page.locator('tr[data-row]:visible').count()==3
 page.locator('#search').fill('PushT');assert page.locator('tr[data-row]:visible').count()==1
 page.locator('tr[data-row]:visible').get_by_role('link',name='코드').click();assert page.locator('h1').inner_text()=='Diffusion Policy'
 page.get_by_role('link',name='robot_arm.py',exact=True).first.click();page.locator('#L1').wait_for(state='visible')
 page.goto(u+'videos.html?model=act&group=주%20교차%20평가&device=NPU')
 assert page.locator('.vid:visible').count()==2
 v=page.locator('.vid:visible video').first;v.evaluate("(v)=>{v.muted=true; return v.play()}")
 page.wait_for_function("Array.from(document.querySelectorAll('video')).some(v=>v.currentTime>0.2 && v.videoWidth>0)")
 movies=page.evaluate("Array.from(document.querySelectorAll('video')).filter(v=>v.currentTime>0).map(v=>({width:v.videoWidth,height:v.videoHeight,time:v.currentTime}))")
 page.locator('.vid:visible summary').first.click()
 assert page.locator('.vid:visible').first.get_by_text('원 측정값').is_visible()
 page.goto(u+'compare.html?model=act')
 assert 'ACT' in page.locator('#pair-choice option:checked').inner_text()
 page.locator('#pair-play').click()
 page.wait_for_function("Array.from(document.querySelectorAll('.comparepane video')).every(v=>!v.paused && v.currentTime>0.2 && v.videoWidth>0)")
 page.get_by_role('button',name='함께 일시정지').click()
 assert page.evaluate("Array.from(document.querySelectorAll('.comparepane video')).every(v=>v.paused)")
 page.locator('#pair-reset').click()
 assert page.evaluate("Array.from(document.querySelectorAll('.comparepane video')).every(v=>v.currentTime<0.2)")
 page.goto(u+'models/humanvla.html#videos');assert '0편' in page.locator('#videos h2').inner_text()
 page.goto(u+'inventory.html')
 assert page.locator('tr[data-repo]').count()==215
 page.locator('#repo-search').fill('tt-metal')
 assert page.locator('tr[data-repo]:visible').count()>0 and page.locator('tr[data-repo]:visible').count()<215
 page.goto(u+'report.html#world');assert page.locator('#world').count()==1
 page.set_viewport_size({'width':390,'height':844});page.goto(u);page.screenshot(path=str(out/'mobile.png')); assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1')
 page.goto(u+'videos.html?model=act');assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1')
 page.goto(u+'models/mapush.html')
 assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1')
 if page.locator('#episodes [data-episode-filter]').count():
  page.locator('[data-episode-filter=protocol]').select_option(label='중간 정책 · PPO·Adam 10회 · 저자 300환경')
  page.locator('[data-episode-filter=slot]').fill('0')
  expected=6 if '--final' in sys.argv else 4
  assert page.locator('#episodes tbody tr:visible').count()==expected
  page.locator('[data-episode-filter=outcome]').select_option(value='0')
  assert all('실패' in x for x in page.locator('#episodes tbody tr:visible').all_inner_texts())
  assert page.locator('#experiments img').first.evaluate('img=>img.complete && img.naturalWidth>0')
  page.goto(u+'compare.html?pair=mapush-118da7991e')
  assert '상위 정책' in page.locator('#pair-choice option:checked').inner_text()
  page.locator('#pair-play').click()
  page.wait_for_function("Array.from(document.querySelectorAll('.comparepane video')).every(v=>v.currentTime>.2 && v.videoWidth>0)")
  page.goto(u+'compare.html?pair=mapush-48a8f1ea11')
  assert '300환경' in page.locator('#pair-choice option:checked').inner_text()
 if '--all' in sys.argv:
  page.goto(u+'videos.html')
  sources=page.locator('.vid video source').evaluate_all("nodes=>nodes.map(n=>n.src)")
  dimensions=set()
  for url in sources:
   result=page.evaluate("""async url=>{
        const v=document.createElement('video');
        v.muted=true; v.playsInline=true;
        v.style.cssText='position:fixed;left:5px;top:5px;width:80px;height:60px;z-index:100';document.body.appendChild(v);
        const timeout=new Promise((_,reject)=>setTimeout(()=>reject(Error('video timed out: '+url)),12000));
        const read=async()=>{
          v.src=url;
          const frame=new Promise(resolve=>v.requestVideoFrameCallback((_,info)=>resolve([info.width,info.height,info.presentedFrames])));
          await v.play();
          return await frame;
        };
        try{return await Promise.race([timeout,read()]);}
        finally{v.pause();v.removeAttribute('src');v.load();v.remove();}
      }""",url)
   assert all(x>0 for x in result),(url,result)
   dimensions.add(tuple(result[:2]))
  print('decoded every rollout in Chromium:',len(sources),'videos,',sorted(dimensions))
 assert not errors,errors
 browser.close();print('desktop, mobile, code, filters, real video playback, report anchors passed',movies)
