"""Synchronize the actual same-state camera streams; hold the last frame after each run ends."""
import json, subprocess
from pathlib import Path
from hashlib import sha256
D=Path(__file__).parent
study=json.loads((D/'vla-learning-controls.json').read_text())
S=Path('/data/s2/minseok/fp32-nov29/vla-libero')
(D/'pairs').mkdir(exist_ok=True)
tags={'pi0':'pi0_torch','openvla-oft':'oft_torch','vla-adapter':'adapter_torch','mergevla':'merge_tall'}
manifest=[]
cases=[(model,2,res,res) for model,res in study['results'].items()]
if 'extended_adapter' in study:cases.append(('vla-adapter',96,study['extended_adapter'],study['results']['vla-adapter']))
for model,updates,res,base_res in cases:
 tag=tags[model]
 for pair in res['matched_rollouts']:
  ev=pair['eval'];init=pair['init_id']
  src0=D/'clips'/next(x['file'] for x in base_res['rollouts'] if x['train']=='base' and x['eval']==ev and x['init_id']==init)
  fresh=next((x for x in res['rollouts'] if x['train'] in ('tt','tt-96') and x['eval']==ev and x['init_id']==init),None)
  if fresh:src1=D/'clips'/fresh['file']
  else:
   prior=json.loads((S/'results'/(tag+'.json')).read_text())
   prec=next(x for x in prior['rollouts'] if x['train'] in ('tt','tt-96') and x['eval']==ev)
   src1=Path(prec['video'])
  videos=[src0,src1]
  suffix='' if updates==2 else f'-{updates}'
  output=D/'pairs'/f'{model}{suffix}-{ev}-init{init}.mp4'
  if not output.exists() or any(x.stat().st_mtime>output.stat().st_mtime for x in videos):
   opt=['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(src0),'-i',str(src1)]
   duration=max(float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(p)])) for p in videos)
   vf=';'.join(f"[{i}:v]scale=160:160,pad=160:180:0:20:black,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:text='{label}':fontsize=11:fontcolor=white:x=6:y=3,tpad=stop_mode=clone:stop_duration=60[v{i}]" for i,label in enumerate(['Original',f'After {updates} updates']))+';[v0][v1]hstack=inputs=2[v]'
   subprocess.run(opt+['-filter_complex_threads','1','-filter_complex',vf,'-map','[v]','-t',str(duration),'-r','10','-an','-c:v','libx264','-threads','1','-crf','30','-preset','medium','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],check=True)
  manifest.append(dict(model=model,updates=updates,evaluator=ev,initial_state=init,video=output.name,sha256=sha256(output.read_bytes()).hexdigest(),original_file=src0.name,after_file=src1.name,original_mp4_sha=sha256(src0.read_bytes()).hexdigest(),after_mp4_sha=sha256(src1.read_bytes()).hexdigest(),original_success=pair['pre_success'],after_success=pair['post_success'],original_steps=pair['pre_steps'],after_steps=pair['post_steps'],fresh_after=bool(fresh),pixels_per_camera=[160,160],fps=10,shorter_episode='last frame held'))
(D/'pairs'/'manifest.json').write_text(json.dumps(manifest,indent=2))
print([(r['video'],(D/'pairs'/r['video']).stat().st_size) for r in manifest])
