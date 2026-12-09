"""Compress two original measured camera recordings, keeping frame count and duration."""
from pathlib import Path
import json,subprocess
root=Path(__file__).resolve().parent
p=root/'results/octo-gain-extended.json';base=root/'results/octo-gain-roll.json'
if p.exists():
 n=json.loads(p.read_text())['rollouts']; old=json.loads(base.read_text())['rollouts']
 scored=[]
 for i,t in enumerate(n):
  if t['state']!='extended':continue
  combined=old+n;k=next(k for k,v in enumerate(combined) if v['state']=='base' and v['init']==t['init']);a=combined[k];assert a['initial_sha256']==t['initial_sha256']
  if sum(t['state']=='extended' for t in n)<3:continue
  scored.append((a['success']==t['success'],t['init'],k,i,a,t))
 if scored:
  _,init,k,i,a,t=min(scored)
  meta={'selection':'lowest index with changed success, otherwise lowest paired index','init':init,'before':a,'after':t,'rescaling':'128x128, original frame rate/frame count'}
  for label,original in [('before',a.get('clip',f'octo-roll-{k}.mp4')),('after',t.get('clip',f'octo-extended-{i}.mp4'))]:
   src=root/'clips'/original;dst=root/'public'/('octo-'+label+'.mp4')
   subprocess.run(['ffmpeg','-nostdin','-y','-v','error','-i',str(src),'-map','0:v:0','-vf','scale=128:128','-c:v','libx264','-preset','slow','-crf','29','-threads','1','-pix_fmt','yuv420p','-movflags','+faststart',str(dst)],check=True)
   probe=lambda p:json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames,r_frame_rate,duration','-of','json',str(p)]))['streams'][0]
   assert probe(src)==probe(dst)
   meta[label]['encoded_video']=dst.name;meta[label]['probe']=probe(dst)
  (root/'public/octo-video.json').write_text(json.dumps(meta,indent=2))
