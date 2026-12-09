"""Show the single paired switch from failure to success after the original two updates on the x8 evaluator."""
import subprocess,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
rows=json.loads((root/'results/octo-gain-roll.json').read_text())['rollouts']
assert len(rows)==6
selected=[(i,r) for i,r in enumerate(rows) if r['init']==2]
assert [r['state'] for i,r in selected]==['base','tt'] and selected[0][1]['initial_sha256']==selected[1][1]['initial_sha256'] and [r['success'] for i,r in selected]==[False,True]
meta={'selection':'only failed-to-success transition among all three matched initial states in two-update experiment','seed':7,'rows':[]}
for (i,r),name in zip(selected,['before','after']):
 src=root/'clips'/f'octo-roll-{i}.mp4';dst=root/'public'/f'octo-two-{name}.mp4'
 subprocess.run(['ffmpeg','-nostdin','-y','-v','error','-i',str(src),'-map','0:v:0','-vf','scale=128:128','-c:v','libx264','-preset','slow','-crf','28','-threads','1','-pix_fmt','yuv420p','-movflags','+faststart',str(dst)],check=True)
 probe=lambda f:json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames,r_frame_rate,duration','-of','json',str(f)]))['streams'][0]
 assert probe(src)==probe(dst)
 meta['rows'].append({**r,'file':dst.name,'sha256':hashlib.sha256(dst.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'probe':probe(dst)})
(root/'public/octo-two-clips.json').write_text(json.dumps(meta,indent=2))
